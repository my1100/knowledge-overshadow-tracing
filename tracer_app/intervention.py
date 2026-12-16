"""
Intervention Module for Overshadowing Attribution
** DOES INTERVENTION AT ALL LAYERS **

THIS VERSION SUPPORTS TWO INTERVENTION METHODS:

  method="bias"  (default, ORIGINAL behavior -- unchanged):
      Additive constant bias to the pre-softmax attention logits for a target
      key position, via causal-mask modification.
      attn = softmax(QK^T/sqrt(d) + causal_mask + bias_mask)

  method="kappa" (NEW, position-deconfounded):
      Multiplicative scaling of the pre-softmax score COLUMN for a target key
      position, applied by scaling that position's post-RoPE key vector by
      kappa. This is mathematically equivalent to multiplying the entire
      pre-softmax score score(q, p) by kappa, *uniformly across all RoPE
      bands and independent of position*.

WHY method="kappa" CANCELS RoPE's EFFECT ON THE MEASUREMENT
-----------------------------------------------------------
The pre-softmax score factorizes exactly as
    score(q, p) = Re[ sum_i c_i(q,p) * exp(i (q-p) theta_i) ]
where c_i = q^(i) * conj(k_p^(i)) is CONTENT-only (no position) and
exp(i(q-p)theta_i) is POSITION-only (the RoPE phase).

The original additive bias is added AFTER the positional phase has shaped the
score, so the *effect* of a constant bias passed through softmax depends on the
position-dependent baseline magnitude -- a position confound baked into the
formula itself (this is the position-0 / question-region artifact).

Scaling the target key vector by kappa multiplies c_i by kappa for every band
and every query. Because a scalar commutes through the sum,
    Re[ sum_i (kappa c_i) exp(i(q-p)theta_i) ] = kappa * score(q, p),
i.e. the probe becomes a position-INVARIANT multiplicative scaling of the
score. RoPE is still fully active in the forward pass (the model still
hallucinates identically); RoPE is removed only from the *measurement
instrument*, deconfounding S(p) from position.

NOTE: exact for the pre-softmax score; softmax is nonlinear so a residual
(much smaller) position dependence can remain via attention-row sharpness.
Validate by regressing |S(p)| against position under both methods and
confirming the kappa slope is substantially flatter (see module docstring of
the project notes).

REQUIREMENTS
------------
- method="bias": model loaded with attn_implementation="eager" (mask hook
  needs the 4D causal mask), exactly as before.
- method="kappa": does NOT require eager (it patches the rotary application,
  not the mask), but eager remains recommended so the rest of the pipeline
  (and the bias method) keeps working unchanged.

Modify this file to change intervention methodology without touching the web server.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import functools
import importlib
import math
import sys


# =============================================================================
# UNWRAP HELPER (used by kappa hooks)
# =============================================================================

def _find_forward_globals(attn_module) -> dict:
    """
    Find the ``__globals__`` dict where the attention module's RoPE function
    (``apply_rotary_pos_emb``) is defined.

    HF transformers' ``forward`` is wrapped in different ways across versions:
        - plain bound method                       -> .__func__.__globals__
        - functools.partial wrapping a function    -> .func.__globals__
        - decorator chains via @functools.wraps    -> .__wrapped__.__globals__
        - nested combinations of the above

    On current OLMo-2 transformers, ``attn.forward`` is a ``functools.partial``
    that, when unwrapped, points at a dispatcher in ``transformers.integrations``
    -- a module that does NOT define ``apply_rotary_pos_emb``. So unwrapping
    ``forward`` and inspecting *its* globals is unreliable.

    The *modeling* module (e.g. ``transformers.models.olmo2.modeling_olmo2``)
    is where ``apply_rotary_pos_emb`` actually lives, and it is also the
    module that defines the attention class. We prefer that module's globals
    directly: look up ``type(attn_module).__module__`` in ``sys.modules`` and
    use its ``__dict__``. That dispatch is deterministic and version-stable.

    Only if the class's module turns out NOT to contain
    ``apply_rotary_pos_emb`` do we fall back to chasing ``forward``'s wrappers,
    so behavior on older/atypical models stays identical.
    """
    # Primary path: the module that DEFINES the attention class.
    cls_module_name = type(attn_module).__module__
    if cls_module_name in sys.modules:
        mod = sys.modules[cls_module_name]
        g = vars(mod)
        if "apply_rotary_pos_emb" in g:
            return g
    # Fallback: try to import the module by name (rare path).
    try:
        mod = importlib.import_module(cls_module_name)
        g = vars(mod)
        if "apply_rotary_pos_emb" in g:
            return g
    except Exception:
        pass
    # Last resort: unwrap forward, in case the model is non-standard.
    obj = attn_module.forward
    for _ in range(8):
        if hasattr(obj, "__globals__") and "apply_rotary_pos_emb" in obj.__globals__:
            return obj.__globals__
        if hasattr(obj, "__func__"):
            obj = obj.__func__
            continue
        if isinstance(obj, functools.partial):
            obj = obj.func
            continue
        if hasattr(obj, "__wrapped__"):
            obj = obj.__wrapped__
            continue
        break
    raise RuntimeError(
        f"method='kappa' could not locate apply_rotary_pos_emb for "
        f"{type(attn_module).__module__}.{type(attn_module).__name__}. The "
        f"attention module does not expose RoPE through its defining module's "
        f"globals, and unwrapping forward did not find it either. This model's "
        f"RoPE plumbing is unusual; adapt _find_forward_globals or use "
        f"method='bias'."
    )


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default bias values for intervention (in logit space)
# These correspond roughly to scale factors: bias = log(scale)
# scale=0.3 -> bias≈-1.2, scale=3.0 -> bias≈1.1
DEFAULT_SCALE_FACTORS = [0.3, 3.0]  # Keep for API compatibility
DEFAULT_BIAS_VALUES = [-1.2, 1.1]   # Corresponding bias values

# Intervention method names
METHOD_BIAS = "bias"     # original additive pre-softmax bias (default)
METHOD_KAPPA = "kappa"   # new position-deconfounded multiplicative score scaling
DEFAULT_METHOD = METHOD_BIAS

# Contrastive decoding defaults.
# CONTRASTIVE_DEFAULT_KAPPA is the (hardcoded) multiplicative key-scale applied
# to overshadower positions in the kappa intervened pass. Kappa < 1 shrinks the
# overshadower's contribution. Notes indicate kappa needs a smaller factor than
# bias; 0.3 is a reasonable starting point. Tune here.
CONTRASTIVE_DEFAULT_KAPPA = 0.3
# Overshadowees (contributors) get the reciprocal-ish amplification in the
# intervened pass so contrastive voting can push toward them.
CONTRASTIVE_DEFAULT_OVERSHADOWEE_KAPPA = 3.0
# Default contrastive hyperparameters (UI overrides these).
CONTRASTIVE_DEFAULT_ALPHA = 1.0   # redistribution strength: logp += alpha * gate(delta)
# Dead-zone threshold (in NATS of log-prob shift). Tokens whose log-prob moved
# less than ~tau under kappa are treated as "did not move" and left at their
# healthy base value. The gate ramps in smoothly around tau (see _smooth_gate).
CONTRASTIVE_DEFAULT_TAU = 0.2
# Smoothness (in nats) of the soft dead-zone gate. Smaller -> closer to a hard
# threshold at tau; larger -> gentler ramp. ~tau/2 is a reasonable default.
CONTRASTIVE_DEFAULT_GATE_TEMP = 0.1
# How many of the FIRST post-prefix steps receive the redistribution treatment.
# Default 1: only the first (hallucination-commit) token is corrected; every
# step after that is generated CLEAN (single forward, no intervention) so the
# model's downstream reasoning is fully preserved.
CONTRASTIVE_DEFAULT_INTERVENTION_STEPS = 1

# Target layers will be computed dynamically based on model architecture.
# We now intervene across ALL layers (ratio = 1.0). Previously this targeted
# only the last ~25% of layers; switched to full-depth intervention.
DEFAULT_TARGET_LAYER_RATIO = 1.0


def scale_to_bias(scale: float) -> float:
    """Convert a scale factor to an attention bias value.
    
    The relationship is approximately: bias ≈ log(scale)
    - scale < 1 -> negative bias (reduce attention)
    - scale > 1 -> positive bias (increase attention)
    """
    if scale <= 0:
        return -10.0  # Large negative bias
    return math.log(scale)


def scale_to_kappa(scale: float) -> float:
    """Convert a scale factor to a kappa (multiplicative score scaling) value.

    For the kappa method the scale factor IS the multiplicative factor applied
    to the pre-softmax score column: kappa = scale. We keep this as an explicit
    function so the relationship is documented and easy to change.

    - scale < 1 -> kappa < 1 -> shrink this position's content contribution
    - scale > 1 -> kappa > 1 -> amplify this position's content contribution

    scale <= 0 is clamped to a tiny positive epsilon (kappa must be positive;
    a non-positive kappa would flip the sign of the content term, which is not
    the intended "scale the content strength" semantics).
    """
    if scale <= 0:
        return 1e-4
    return float(scale)


def _smooth_gate(delta, tau: float, temp: float):
    """
    Smooth dead-zone gate for the redistribution objective.

    Returns delta scaled by a smooth factor that is ~0 when |delta| is well below
    tau (the token "did not move" -> leave it at its base value) and ~1 when
    |delta| is well above tau (the token genuinely moved under kappa -> apply the
    full shift). The ramp is a logistic in (|delta| - tau)/temp, so there is no
    discontinuity at tau (avoids step-to-step jitter from a hard threshold).

        gate(delta) = delta * sigmoid((|delta| - tau) / temp)

    delta: per-token log-prob shift tensor (logp_kappa - logp_base).
    tau:   dead-zone half-width in nats.
    temp:  ramp smoothness in nats (smaller -> sharper, closer to hard threshold).
    """
    if temp <= 0:
        # Degenerate to a hard threshold if temp is non-positive.
        keep = (delta.abs() > tau).to(delta.dtype)
        return delta * keep
    factor = torch.sigmoid((delta.abs() - tau) / temp)
    return delta * factor


def get_default_target_layers(num_layers: int) -> List[int]:
    """
    Compute default target layers based on model size.

    Now returns ALL layers [0, num_layers) so the intervention is applied at
    full depth. (DEFAULT_TARGET_LAYER_RATIO == 1.0 gives the same result via the
    generic formula below; kept explicit here so the all-layers behavior is
    obvious and robust to future ratio changes.)
    """
    if DEFAULT_TARGET_LAYER_RATIO >= 1.0:
        return list(range(num_layers))
    num_target = max(1, int(num_layers * DEFAULT_TARGET_LAYER_RATIO))
    start_layer = num_layers - num_target
    return list(range(start_layer, num_layers))


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TokenAttribution:
    """Attribution result for a single prompt token."""
    position: int
    token_text: str
    token_id: int
    scale_deltas: Dict[str, float]  # scale_factor -> delta_log_prob
    avg_abs_delta: float
    classification: str  # "overshadower", "overshadowee", or "unclear"
    classification_score: float


@dataclass
class AttributionResult:
    """Full attribution result for a highlighted sequence."""
    attributions: List[TokenAttribution]
    baseline_log_prob: float
    scale_factors: List[float]
    highlighted_indices: List[int]
    highlighted_text: str
    max_overshadower_score: float
    max_overshadowee_score: float
    method: str = DEFAULT_METHOD  # which intervention method produced this


# =============================================================================
# INTERVENTION MANAGER
# =============================================================================

class InterventionManager:
    """
    Manages attention interventions.

    Two methods are supported:

    method="bias" (original): modifies the 4D causal attention mask, adding a
    constant bias to the key column for target positions BEFORE softmax.
    Requires attn_implementation="eager".

    method="kappa" (new): patches the attention module's rotary application so
    that, after RoPE is applied, the KEY vector at each target position is
    multiplied by kappa. This scales the pre-softmax score column for that
    position by exactly kappa, uniformly across all RoPE bands and independent
    of absolute position -- a position-deconfounded probe. Does not require
    eager attention.
    """
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.hooks = []
        # state for the kappa rotary monkey-patch (method="kappa")
        self._kappa_patches = []     # list of globals dicts that we have patched
        self._pristine_rotary = {}   # id(globals_dict) -> the TRUE original
                                     # apply_rotary_pos_emb, captured ONCE before
                                     # any kappa patch. Stays for the manager's
                                     # lifetime so nested/repeated patches all
                                     # compose on top of the original, not on
                                     # top of a previously-installed patch.
        self._kappa_active_fns = {}  # id(globals_dict) -> the patched
                                     # apply_rotary_pos_emb currently installed for
                                     # that dict. Lets _swap_kappa() toggle the
                                     # patch on/off in place (contrastive decoding
                                     # needs a kappa-on and a kappa-off forward per
                                     # step without re-registering).
        self.num_layers = self._get_num_layers()
        self._layer_accessor = self._detect_layer_accessor()
        self._attn_accessor = self._detect_attn_accessor()
        print(f"[InterventionManager] Detected {self.num_layers} layers in model")
        print(f"[InterventionManager] Layer accessor: {self._layer_accessor}")
        print(f"[InterventionManager] Attention accessor: {self._attn_accessor}")
    
    def _get_num_layers(self) -> int:
        """Get the number of layers in the model."""
        # Try different model architectures
        
        # Qwen, Llama, OLMo, Mistral style: model.model.layers
        if hasattr(self.model, "model"):
            inner = self.model.model
            if hasattr(inner, "layers"):
                return len(inner.layers)
            # Some models use model.model.transformer.blocks
            if hasattr(inner, "transformer") and hasattr(inner.transformer, "blocks"):
                return len(inner.transformer.blocks)
        
        # GPT-2 style: model.transformer.h
        if hasattr(self.model, "transformer"):
            if hasattr(self.model.transformer, "h"):
                return len(self.model.transformer.h)
            if hasattr(self.model.transformer, "blocks"):
                return len(self.model.transformer.blocks)
        
        # Direct layers attribute
        if hasattr(self.model, "layers"):
            return len(self.model.layers)
        
        # Try to find any list of layers by searching common names
        for attr_name in ['encoder', 'decoder', 'blocks', 'layer']:
            if hasattr(self.model, attr_name):
                attr = getattr(self.model, attr_name)
                if hasattr(attr, '__len__') and len(attr) > 0:
                    return len(attr)
        
        # Fallback - try to count parameters that look like layer indices
        print("[InterventionManager] Warning: Could not detect layer count, defaulting to 28")
        return 28
    
    def _detect_layer_accessor(self) -> str:
        """Detect how to access layers in this model."""
        if hasattr(self.model, "model"):
            inner = self.model.model
            if hasattr(inner, "layers"):
                return "model.model.layers"
            if hasattr(inner, "transformer") and hasattr(inner.transformer, "blocks"):
                return "model.model.transformer.blocks"
        if hasattr(self.model, "transformer"):
            if hasattr(self.model.transformer, "h"):
                return "model.transformer.h"
            if hasattr(self.model.transformer, "blocks"):
                return "model.transformer.blocks"
        if hasattr(self.model, "layers"):
            return "model.layers"
        return "unknown"
    
    def _detect_attn_accessor(self) -> str:
        """Detect how to access attention in layers."""
        try:
            layer = self._get_layer(0)
            if hasattr(layer, "self_attn"):
                return "self_attn"
            if hasattr(layer, "attn"):
                return "attn"
            if hasattr(layer, "attention"):
                return "attention"
        except:
            pass
        return "unknown"
    
    def get_default_target_layers(self) -> List[int]:
        """Get default target layers for this model."""
        return get_default_target_layers(self.num_layers)
    
    def _get_layer(self, layer_idx: int):
        """Get a specific layer module."""
        if layer_idx >= self.num_layers:
            raise ValueError(f"Layer index {layer_idx} out of range (model has {self.num_layers} layers)")
        
        if hasattr(self.model, "model"):
            inner = self.model.model
            if hasattr(inner, "layers"):
                return inner.layers[layer_idx]
            if hasattr(inner, "transformer") and hasattr(inner.transformer, "blocks"):
                return inner.transformer.blocks[layer_idx]
        if hasattr(self.model, "transformer"):
            if hasattr(self.model.transformer, "h"):
                return self.model.transformer.h[layer_idx]
            if hasattr(self.model.transformer, "blocks"):
                return self.model.transformer.blocks[layer_idx]
        if hasattr(self.model, "layers"):
            return self.model.layers[layer_idx]
        raise ValueError(f"Unknown model architecture - cannot access layer {layer_idx}")
    
    def _get_attention_module(self, layer):
        """Get the attention module from a layer. Returns the layer itself if attention is not a separate module."""
        # Check if self_attn is a module (not a function)
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            if hasattr(attn, 'register_forward_pre_hook'):
                return attn
        if hasattr(layer, "attn"):
            attn = layer.attn
            if hasattr(attn, 'register_forward_pre_hook'):
                return attn
        if hasattr(layer, "attention"):
            attn = layer.attention
            if hasattr(attn, 'register_forward_pre_hook'):
                return attn
        # Fallback: return the layer itself
        return layer
    
    def clear_hooks(self):
        """Remove all registered hooks AND undo any kappa rotary patches."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        # restore any monkey-patched apply_rotary_pos_emb (method="kappa")
        # Restore each patched globals dict to its TRUE pristine
        # apply_rotary_pos_emb. Multiple layers in target_layers usually share
        # the same globals dict (their attention modules are instances of the
        # same class), so dedupe by id before restoring.
        seen = set()
        for g in self._kappa_patches:
            gid = id(g)
            if gid in seen:
                continue
            seen.add(gid)
            if gid in self._pristine_rotary:
                g["apply_rotary_pos_emb"] = self._pristine_rotary[gid]
        self._kappa_patches = []
        self._kappa_active_fns = {}
        # NOTE: self._pristine_rotary is intentionally NOT cleared. It's a
        # cache of the true originals for this manager's lifetime; future
        # patches compose on top of those originals.
    
    def _swap_kappa(self, active: bool):
        """
        Fast in-place toggle of the kappa rotary patch WITHOUT re-registering.

        Used by the contrastive-decoding generation path, which needs to run two
        forwards per step -- one with kappa applied (active=True) and one clean
        (active=False) -- on the SAME context, without tearing down and rebuilding
        the patch each time.

        Mechanism: setup_multi_position_kappa_scaling() (or setup_position_kappa_
        scaling) has already installed a patched apply_rotary_pos_emb into each
        target globals dict and recorded both the patched function (in
        self._kappa_patches) and the TRUE pristine original (in
        self._pristine_rotary[id(g)]). Here we simply point each patched globals
        dict at either its patched function (active=True) or its pristine original
        (active=False). Because the patched closure always composes on top of the
        pristine original (see _patch_rotary_for_*), flipping back and forth is
        safe and can never compound (no kappa^N).

        Requires that a kappa patch is currently installed; on the bias method
        self._kappa_patches is empty and this is a no-op.
        """
        if not self._kappa_patches:
            return
        seen = set()
        for g in self._kappa_patches:
            gid = id(g)
            if gid in seen:
                continue
            seen.add(gid)
            if active:
                # restore the patched function we cached for this globals dict
                patched = self._kappa_active_fns.get(gid)
                if patched is not None:
                    g["apply_rotary_pos_emb"] = patched
            else:
                # swap to the pristine original (kappa off)
                if gid in self._pristine_rotary:
                    g["apply_rotary_pos_emb"] = self._pristine_rotary[gid]

    def setup_position_attention_scaling(
        self, 
        scale_factor: float, 
        target_positions: List[int], 
        target_layers: List[int]
    ):
        """
        Apply attention bias to specific positions. (method="bias", ORIGINAL.)
        
        This method maintains API compatibility with the old hidden-state scaling
        approach, but internally converts scale factors to attention biases.
        
        The bias is added to the attention mask for target positions:
          modified_mask[:, :, :, p] = original_mask[:, :, :, p] + bias_value
        
        This increases (positive bias) or decreases (negative bias) attention
        TO position p from all other positions, before softmax.
        
        Args:
            scale_factor: Multiplier (< 1 dampens, > 1 amplifies) - converted to bias
            target_positions: List of token positions to apply bias
            target_layers: List of layer indices to apply the intervention
        """
        # Convert scale factor to bias value
        bias_value = scale_to_bias(scale_factor)
        self._setup_attention_bias(bias_value, target_positions, target_layers)
    
    def _setup_attention_bias(
        self,
        bias_value: float,
        target_positions: List[int],
        target_layers: List[int]
    ):
        """
        Set up attention bias intervention.
        
        For each target layer, registers a pre-hook on the decoder layer
        that modifies the attention_mask to include bias at target positions.
        
        Args:
            bias_value: Additive bias in logit space. Positive = more attention.
            target_positions: List of position indices to bias.
            target_layers: List of layer indices where bias should be applied.
        """
        self.clear_hooks()
        
        def make_hook(layer_idx):
            def hook(module, args, kwargs):
                # The decoder layer receives attention_mask as a kwarg or positional arg
                mask = kwargs.get('attention_mask', None)
                
                # Try to find mask in positional args if not in kwargs
                if mask is None and len(args) > 1:
                    # In OLMo/Llama with eager attention, mask is typically args[1]
                    mask = args[1]
                
                if mask is None:
                    # No mask found - can't apply bias intervention
                    # This usually means the model wasn't loaded with attn_implementation="eager"
                    return None
                
                # mask shape: [batch, num_heads_or_1, seq_len, kv_len]
                # We add bias to column p (the key dimension) for target positions
                # This affects how much ALL positions attend TO position p
                modified_mask = mask.clone()
                kv_len = modified_mask.shape[-1]
                
                for p in target_positions:
                    if p < kv_len:
                        # Add bias to all attention TO position p
                        modified_mask[:, :, :, p] = modified_mask[:, :, :, p] + bias_value
                
                # Return modified kwargs/args
                if 'attention_mask' in kwargs:
                    new_kwargs = dict(kwargs)
                    new_kwargs['attention_mask'] = modified_mask
                    return args, new_kwargs
                else:
                    # Mask was in positional args (typical for OLMo with eager attn)
                    new_args = list(args)
                    new_args[1] = modified_mask
                    return tuple(new_args), kwargs
            
            return hook
        
        # Register hooks on decoder layers (not attention modules)
        for layer_idx in target_layers:
            layer = self._get_layer(layer_idx)
            try:
                hook = layer.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
            except TypeError:
                # Older PyTorch without with_kwargs support
                hook = layer.register_forward_pre_hook(make_hook(layer_idx))
            self.hooks.append(hook)

    # -------------------------------------------------------------------------
    # NEW: method="kappa" -- position-deconfounded multiplicative score scaling
    # -------------------------------------------------------------------------

    def setup_position_kappa_scaling(
        self,
        scale_factor: float,
        target_positions: List[int],
        target_layers: List[int],
    ):
        """
        Apply position-deconfounded multiplicative score scaling. (method="kappa".)

        Implementation: for each target layer's attention module, monkey-patch
        the `apply_rotary_pos_emb` function (as seen in that module's forward
        globals) so that, after RoPE is applied, the KEY tensor's slice at each
        target key position is multiplied by kappa = scale_to_kappa(scale).

        Scaling the post-RoPE key vector at position p by kappa multiplies the
        content coefficient c_i = q^(i) * conj(k_p^(i)) by kappa for every band
        i and every query position q. Since a scalar commutes through the band
        sum, the pre-softmax score column for p is scaled by exactly kappa,
        with the RoPE positional phase exp(i(q-p)theta_i) left intact. The
        scaling is therefore uniform across bands and independent of where p
        sits -- the position confound in the additive-bias probe is removed.

        Args:
            scale_factor: scale (<1 shrink, >1 amplify); kappa = scale.
            target_positions: key positions whose score column is scaled.
            target_layers: layer indices to apply the intervention.
        """
        self.clear_hooks()
        kappa = scale_to_kappa(scale_factor)
        target_pos_set = set(int(p) for p in target_positions)

        for layer_idx in target_layers:
            layer = self._get_layer(layer_idx)
            attn = self._get_attention_module(layer)
            self._patch_rotary_for_kappa(attn, kappa, target_pos_set)

    def setup_multi_position_kappa_scaling(
        self,
        position_scales: Dict[int, float],
        target_layers: List[int],
    ):
        """
        Apply position-deconfounded multiplicative scaling with a DIFFERENT
        kappa per position. Used by the correction-generation path so that
        overshadowers and overshadowees can be scaled with different factors
        (e.g. overshadower_scale=0.3 at one set of positions, overshadowee_scale
        =3.0 at another) in the same forward pass.

        position_scales: dict mapping position -> scale factor. Each entry is
        converted to kappa via scale_to_kappa(). Positions not in the dict are
        left at kappa = 1 (no change). The post-RoPE key tensor at each target
        position is multiplied by its kappa; equivalent to scaling that key's
        pre-softmax score column by kappa, uniformly across all RoPE bands and
        independent of where it sits.
        """
        self.clear_hooks()
        # convert scales -> kappa; positions are integer keys
        position_kappas = {
            int(pos): scale_to_kappa(s) for pos, s in position_scales.items()
        }
        for layer_idx in target_layers:
            layer = self._get_layer(layer_idx)
            attn = self._get_attention_module(layer)
            self._patch_rotary_for_multi_kappa(attn, position_kappas)

    def _patch_rotary_for_multi_kappa(self, attn_module, position_kappas: Dict[int, float]):
        """
        Per-position kappa variant of _patch_rotary_for_kappa. Builds a
        per-position multiplier vector along the sequence axis (kappa at each
        target position, 1.0 elsewhere) and multiplies the post-RoPE key
        tensor by it. See _patch_rotary_for_kappa for why this scales the
        score column by exactly kappa, position-invariantly.
        """
        g = _find_forward_globals(attn_module)
        if "apply_rotary_pos_emb" not in g:
            raise RuntimeError(
                "method='kappa' could not find apply_rotary_pos_emb in the "
                f"attention module's globals (module="
                f"{type(attn_module).__module__}). This model's RoPE plumbing "
                "differs; adapt _patch_rotary_for_multi_kappa for it, or use "
                "method='bias'."
            )
        # Capture the TRUE original ONCE per globals dict, before any
        # kappa patching. All subsequent patches compose on top of this
        # original -- never on top of a previously-installed patch.
        gid = id(g)
        if gid not in self._pristine_rotary:
            self._pristine_rotary[gid] = g["apply_rotary_pos_emb"]
        true_original = self._pristine_rotary[gid]

        def patched_apply_rotary(q, k, cos, sin, *args, **kwargs):
            q_rot, k_rot = true_original(q, k, cos, sin, *args, **kwargs)
            seq_len = k_rot.shape[-2]
            scale_vec = torch.ones(
                seq_len, device=k_rot.device, dtype=k_rot.dtype
            )
            for p, kappa in position_kappas.items():
                if 0 <= p < seq_len:
                    scale_vec[p] = kappa
            k_rot = k_rot * scale_vec.view(1, 1, seq_len, 1)
            return q_rot, k_rot

        g["apply_rotary_pos_emb"] = patched_apply_rotary
        self._kappa_active_fns[id(g)] = patched_apply_rotary
        self._kappa_patches.append(g)

    def _patch_rotary_for_kappa(self, attn_module, kappa: float, target_pos_set):
        """
        Monkey-patch apply_rotary_pos_emb in the attention module's globals so
        the returned key tensor is scaled by kappa at the target key positions.

        We patch the module-level function referenced by the attention forward
        (HF computes q,k then calls apply_rotary_pos_emb(q, k, cos, sin, ...)).
        The patched version calls the original, then scales k at the target
        positions along the sequence dimension.

        Key tensor shape after RoPE is typically [batch, n_kv_heads, seq, head_dim];
        the sequence axis is dim=-2. We scale k[..., p, :] *= kappa for p in
        target_pos_set (guarding against out-of-range during incremental decode).
        """
        g = _find_forward_globals(attn_module)
        if "apply_rotary_pos_emb" not in g:
            raise RuntimeError(
                "method='kappa' could not find apply_rotary_pos_emb in the "
                f"attention module's globals (module="
                f"{type(attn_module).__module__}). This model's RoPE plumbing "
                "differs; adapt _patch_rotary_for_kappa for it, or use "
                "method='bias'."
            )
        # Capture the TRUE original ONCE per globals dict, before any
        # kappa patching. See _pristine_rotary in __init__ for why this
        # matters when multiple layers (and repeated rounds) patch the
        # same module-level apply_rotary_pos_emb.
        gid = id(g)
        if gid not in self._pristine_rotary:
            self._pristine_rotary[gid] = g["apply_rotary_pos_emb"]
        true_original = self._pristine_rotary[gid]

        def patched_apply_rotary(q, k, cos, sin, *args, **kwargs):
            q_rot, k_rot = true_original(q, k, cos, sin, *args, **kwargs)
            seq_len = k_rot.shape[-2]
            # Build a per-position multiplier on the key sequence axis.
            # Only positions present THIS forward (< seq_len) are scaled.
            scale_vec = torch.ones(
                seq_len, device=k_rot.device, dtype=k_rot.dtype
            )
            for p in target_pos_set:
                if 0 <= p < seq_len:
                    scale_vec[p] = kappa
            # broadcast over [batch, heads, seq, head_dim] -> shape [1,1,seq,1]
            k_rot = k_rot * scale_vec.view(1, 1, seq_len, 1)
            return q_rot, k_rot

        g["apply_rotary_pos_emb"] = patched_apply_rotary
        self._kappa_active_fns[id(g)] = patched_apply_rotary
        self._kappa_patches.append(g)


# =============================================================================
# SEQUENCE PROBABILITY COMPUTATION
# =============================================================================

def compute_sequence_log_prob(
    model, 
    tokenizer, 
    prompt_text: str, 
    token_ids: List[int]
) -> Tuple[float, List[float]]:
    """
    Compute the log probability for a specific sequence of token IDs.
    
    log P(seq|prompt) = Σ log P(token_i | prompt, tokens_1..i-1)
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The input prompt
        token_ids: List of token IDs for the sequence to evaluate
    
    Returns:
        total_log_prob: Sum of log probabilities
        per_token_log_probs: List of per-token log probabilities
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    
    total_log_prob = 0.0
    per_token_log_probs = []
    current_ids = input_ids
    
    with torch.no_grad():
        for token_id in token_ids:
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            
            token_log_prob = log_probs[token_id].item()
            total_log_prob += token_log_prob
            per_token_log_probs.append(token_log_prob)
            
            current_ids = torch.cat([current_ids, torch.tensor([[token_id]], device=device)], dim=1)
    
    return total_log_prob, per_token_log_probs


def compute_sequence_log_prob_with_intervention(
    model,
    tokenizer,
    prompt_text: str,
    token_ids: List[int],
    intervention_manager: InterventionManager,
    scale_factor: float,
    target_positions: List[int],
    target_layers: List[int],
    method: str = DEFAULT_METHOD,
) -> Tuple[float, List[float]]:
    """
    Compute sequence log probability with a position intervention.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The input prompt
        token_ids: List of token IDs for the sequence to evaluate
        intervention_manager: Manager for applying interventions
        scale_factor: Scale factor for the intervention
        target_positions: Positions to apply scaling
        target_layers: Layers to apply the intervention
        method: "bias" (additive pre-softmax bias, original) or
                "kappa" (multiplicative, position-deconfounded). Default "bias".
    
    Returns:
        total_log_prob: Sum of log probabilities under intervention
        per_token_log_probs: List of per-token log probabilities
    """
    if method == METHOD_BIAS:
        intervention_manager.setup_position_attention_scaling(
            scale_factor, target_positions, target_layers
        )
    elif method == METHOD_KAPPA:
        intervention_manager.setup_position_kappa_scaling(
            scale_factor, target_positions, target_layers
        )
    else:
        raise ValueError(
            f"Unknown intervention method {method!r}; "
            f"expected {METHOD_BIAS!r} or {METHOD_KAPPA!r}."
        )
    total_log_prob, per_token_log_probs = compute_sequence_log_prob(
        model, tokenizer, prompt_text, token_ids
    )
    intervention_manager.clear_hooks()
    return total_log_prob, per_token_log_probs


# =============================================================================
# GREEDY GENERATION
# =============================================================================

def generate_greedy(
    model, 
    tokenizer, 
    prompt_text: str, 
    max_new_tokens: int = 100
) -> Tuple[str, List[int], float]:
    """
    Generate sequence using greedy decoding (temperature=0).
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The input prompt
        max_new_tokens: Maximum number of tokens to generate
    
    Returns:
        generated_text: The generated text
        generated_ids: List of generated token IDs
        total_log_prob: Total log probability of the sequence
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    generated_ids = []
    total_log_prob = 0.0
    current_ids = input_ids
    
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.convert_tokens_to_ids('</s>')
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            
            next_token_id = logits.argmax().item()
            next_log_prob = log_probs[next_token_id].item()
            
            generated_ids.append(next_token_id)
            total_log_prob += next_log_prob
            
            if next_token_id == eos_token_id:
                break
            
            current_ids = torch.cat([current_ids, torch.tensor([[next_token_id]], device=device)], dim=1)
    
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, total_log_prob


# =============================================================================
# CLASSIFICATION LOGIC
# =============================================================================

def classify_token(
    scale_deltas: Dict[str, float],
    scale_factors: List[float]
) -> Tuple[str, float]:
    """
    Classify a token as overshadower, overshadowee, or unclear based on scale deltas.
    
    Classification logic:
    - Overshadower: scaling DOWN (< 1) decreases halluc prob (negative delta),
                    scaling UP (> 1) increases halluc prob (positive delta)
    - Overshadowee: scaling DOWN (< 1) increases halluc prob (positive delta),
                    scaling UP (> 1) decreases halluc prob (negative delta)
    
    Args:
        scale_deltas: Dict mapping scale factor (as string) to delta log prob
        scale_factors: List of scale factors used
    
    Returns:
        classification: "overshadower", "overshadowee", or "unclear"
        classification_score: Magnitude of the classification (higher = more confident)
    
    To modify classification:
        - Change the conditions for overshadower/overshadowee
        - Add additional categories
        - Change how classification_score is computed
    """
    down_scales = [s for s in scale_factors if s < 1.0]
    up_scales = [s for s in scale_factors if s > 1.0]
    
    if not down_scales or not up_scales:
        return "unclear", 0.0
    
    down_deltas = [scale_deltas[str(s)] for s in down_scales]
    up_deltas = [scale_deltas[str(s)] for s in up_scales]
    
    avg_down = sum(down_deltas) / len(down_deltas)
    avg_up = sum(up_deltas) / len(up_deltas)
    
    # Overshadower: down negative, up positive
    if avg_down < 0 and avg_up > 0:
        classification = "overshadower"
        classification_score = (avg_up - avg_down) / 2
    # Overshadowee: down positive, up negative
    elif avg_down > 0 and avg_up < 0:
        classification = "overshadowee"
        classification_score = (avg_down - avg_up) / 2
    else:
        classification = "unclear"
        classification_score = 0.0
    
    return classification, classification_score


# =============================================================================
# MAIN ATTRIBUTION FUNCTION
# =============================================================================

def compute_attributions(
    model,
    tokenizer,
    prompt_text: str,
    prompt_tokens: List[Dict],
    response_tokens: List[Dict],
    highlighted_indices: List[int],
    scale_factors: Optional[List[float]] = None,
    target_layers: Optional[List[int]] = None,
    progress_callback: Optional[callable] = None,
    method: str = DEFAULT_METHOD,
) -> AttributionResult:
    """
    Compute overshadowing attributions for highlighted output tokens.
    
    For each prompt token position, applies an intervention with multiple
    scale factors and measures the change in log probability of the highlighted
    sequence.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The input prompt text
        prompt_tokens: List of dicts with 'id' and 'text' for each prompt token
        response_tokens: List of dicts with 'id' and 'text' for each response token
        highlighted_indices: Indices into response_tokens for the sequence to analyze
        scale_factors: List of scale factors (default: [0.3, 3.0])
        target_layers: List of layer indices (default: last ~25% of layers)
        progress_callback: Optional callback(current, total, message) for progress updates
        method: "bias" (original additive pre-softmax bias; DEFAULT, behavior
                unchanged) or "kappa" (new position-deconfounded multiplicative
                score scaling). The returned AttributionResult.method records
                which was used.
    
    Returns:
        AttributionResult with all attribution data
    
    To modify attribution methodology:
        - Change scale_factors or target_layers
        - Switch method between "bias" and "kappa"
        - Modify how baseline is computed
        - Add additional metrics to TokenAttribution
        - Change intervention strategy in InterventionManager
    """
    if method not in (METHOD_BIAS, METHOD_KAPPA):
        raise ValueError(
            f"Unknown intervention method {method!r}; "
            f"expected {METHOD_BIAS!r} or {METHOD_KAPPA!r}."
        )

    if scale_factors is None:
        scale_factors = DEFAULT_SCALE_FACTORS
    
    # Clear CUDA cache before computation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Get the token IDs for the highlighted sequence
    highlighted_token_ids = [response_tokens[i]["id"] for i in highlighted_indices]
    highlighted_text = "".join(response_tokens[i]["text"] for i in highlighted_indices)
    
    # Create intervention manager
    intervention_manager = InterventionManager(model, tokenizer)
    
    # Use dynamic target layers if not specified
    if target_layers is None:
        target_layers = intervention_manager.get_default_target_layers()
        print(f"[compute_attributions] Using target layers: {target_layers}")

    print(f"[compute_attributions] Intervention method: {method}")
    
    # Compute baseline log prob for highlighted sequence
    if progress_callback:
        progress_callback(0, len(prompt_tokens), "Computing baseline...")
    
    baseline_log_prob, _ = compute_sequence_log_prob(
        model, tokenizer, prompt_text, highlighted_token_ids
    )
    
    # For each prompt token position, compute delta log prob for each scale factor
    attributions = []
    
    for pos in range(len(prompt_tokens)):
        if progress_callback:
            progress_callback(
                pos + 1, 
                len(prompt_tokens), 
                f"Analyzing token {pos + 1}/{len(prompt_tokens)}: {repr(prompt_tokens[pos]['text'])}"
            )
        
        scale_deltas = {}
        
        for scale in scale_factors:
            intervened_log_prob, _ = compute_sequence_log_prob_with_intervention(
                model, tokenizer, prompt_text, highlighted_token_ids,
                intervention_manager, scale, [pos], target_layers,
                method=method,
            )
            delta = intervened_log_prob - baseline_log_prob
            scale_deltas[str(scale)] = delta
        
        # Compute average absolute delta
        avg_abs_delta = sum(abs(d) for d in scale_deltas.values()) / len(scale_deltas)
        
        # Classify token
        classification, classification_score = classify_token(scale_deltas, scale_factors)
        
        attributions.append(TokenAttribution(
            position=pos,
            token_text=prompt_tokens[pos]["text"],
            token_id=prompt_tokens[pos]["id"],
            scale_deltas=scale_deltas,
            avg_abs_delta=avg_abs_delta,
            classification=classification,
            classification_score=classification_score
        ))
    
    # Clean up
    intervention_manager.clear_hooks()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Compute max scores for normalization
    max_overshadower_score = max(
        (a.classification_score for a in attributions if a.classification == "overshadower"),
        default=1.0
    )
    max_overshadowee_score = max(
        (a.classification_score for a in attributions if a.classification == "overshadowee"),
        default=1.0
    )
    
    return AttributionResult(
        attributions=attributions,
        baseline_log_prob=baseline_log_prob,
        scale_factors=scale_factors,
        highlighted_indices=highlighted_indices,
        highlighted_text=highlighted_text,
        max_overshadower_score=max_overshadower_score,
        max_overshadowee_score=max_overshadowee_score,
        method=method,
    )


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def attribution_to_dict(attr: TokenAttribution) -> Dict:
    """Convert TokenAttribution to dictionary for JSON serialization."""
    return {
        "position": attr.position,
        "token_text": attr.token_text,
        "token_id": attr.token_id,
        "scale_deltas": attr.scale_deltas,
        "avg_abs_delta": attr.avg_abs_delta,
        "classification": attr.classification,
        "classification_score": attr.classification_score
    }


def result_to_dict(result: AttributionResult) -> Dict:
    """Convert AttributionResult to dictionary for JSON serialization."""
    return {
        "attributions": [attribution_to_dict(a) for a in result.attributions],
        "baseline_log_prob": result.baseline_log_prob,
        "scale_factors": result.scale_factors,
        "highlighted_indices": result.highlighted_indices,
        "highlighted_text": result.highlighted_text,
        "max_overshadower_score": result.max_overshadower_score,
        "max_overshadowee_score": result.max_overshadowee_score,
        "method": result.method,
    }


# =============================================================================
# SCALED GENERATION
# =============================================================================

def generate_with_scaling(
    model,
    tokenizer,
    prompt_text: str,
    overshadower_positions: List[int],
    overshadowee_positions: List[int],
    overshadower_scale: float,
    overshadowee_scale: float,
    target_layers: Optional[List[int]] = None,
    max_new_tokens: int = 100,
    method: str = DEFAULT_METHOD,
) -> Tuple[str, List[int], float, List[List[Dict]]]:
    """
    Generate sequence with scaling applied to specified positions.
    
    Scales down overshadowers and scales up overshadowees to potentially
    reduce hallucinations.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The input prompt
        overshadower_positions: Positions to scale with overshadower_scale
        overshadowee_positions: Positions to scale with overshadowee_scale
        overshadower_scale: Scale factor for overshadowers (typically < 1)
        overshadowee_scale: Scale factor for overshadowees (typically > 1)
        target_layers: Layers to apply intervention (default: last ~25%)
        max_new_tokens: Maximum tokens to generate
        method: "bias" (additive pre-softmax bias, default) or "kappa"
                (position-deconfounded multiplicative score scaling).
    
    Returns:
        generated_text, generated_ids, total_log_prob, per_step_top_k
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    prompt_length = input_ids.shape[1]
    
    # Create intervention manager and set up combined scaling
    intervention_manager = InterventionManager(model, tokenizer)
    
    # Use dynamic target layers if not specified
    if target_layers is None:
        target_layers = intervention_manager.get_default_target_layers()
        print(f"[generate_with_scaling] Using target layers: {target_layers}")
    
    # Build combined scale mask for all positions
    all_positions = list(set(overshadower_positions + overshadowee_positions))
    position_scales = {}
    for pos in overshadower_positions:
        position_scales[pos] = overshadower_scale
    for pos in overshadowee_positions:
        position_scales[pos] = overshadowee_scale  # Overshadowee scale overwrites if overlap
    
    # Set up multi-position scaling
    print(f"[generate_with_scaling] Intervention method: {method}")
    _setup_multi_position_scaling(intervention_manager, position_scales, target_layers, method=method)
    
    generated_ids = []
    total_log_prob = 0.0
    per_step_top_k = []  # Store top-10 at each step
    current_ids = input_ids
    
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.convert_tokens_to_ids('</s>')
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            
            # Get top-10 tokens at this step
            top_probs, top_indices = torch.topk(probs, 10)
            top_k_tokens = [
                {
                    "token_id": int(idx),
                    "token_text": tokenizer.decode([int(idx)]),
                    "prob": float(top_probs[i]),
                    "log_prob": float(log_probs[idx])
                }
                for i, idx in enumerate(top_indices.tolist())
            ]
            per_step_top_k.append(top_k_tokens)
            
            # Greedy selection
            next_token_id = logits.argmax().item()
            next_log_prob = log_probs[next_token_id].item()
            
            generated_ids.append(next_token_id)
            total_log_prob += next_log_prob
            
            if next_token_id == eos_token_id:
                break
            
            current_ids = torch.cat([current_ids, torch.tensor([[next_token_id]], device=device)], dim=1)
    
    intervention_manager.clear_hooks()
    
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, total_log_prob, per_step_top_k


def _setup_multi_position_scaling(
    intervention_manager: InterventionManager,
    position_scales: Dict[int, float],
    target_layers: List[int],
    method: str = DEFAULT_METHOD,
):
    """
    Set up a multi-position intervention. Two methods:

    method="bias" (original): attention bias with a different bias value per
    position. Modifies the 4D causal mask.

    method="kappa" (new): per-position multiplicative kappa scaling of the
    post-RoPE key. Position-invariant by construction (a scalar passes through
    the RoPE-band sum), so the corrective scaling does not inherit the same
    position confound as the additive-bias path.

    Args:
        intervention_manager: The intervention manager
        position_scales: Dict mapping position -> scale factor
        target_layers: Layers to apply the intervention
        method: "bias" or "kappa"
    """
    if method == METHOD_KAPPA:
        intervention_manager.setup_multi_position_kappa_scaling(
            position_scales, target_layers
        )
        return

    if method != METHOD_BIAS:
        raise ValueError(
            f"Unknown intervention method {method!r}; "
            f"expected {METHOD_BIAS!r} or {METHOD_KAPPA!r}."
        )

    intervention_manager.clear_hooks()
    
    # Convert scale factors to bias values
    position_biases = {pos: scale_to_bias(scale) for pos, scale in position_scales.items()}
    
    def make_hook(layer_idx):
        def hook(module, args, kwargs):
            # Get attention mask from kwargs or args
            mask = kwargs.get('attention_mask', None)
            
            # Try to find mask in positional args if not in kwargs
            if mask is None and len(args) > 1:
                mask = args[1]
            
            if mask is None:
                # No mask found - can't apply bias intervention
                return None
            
            # mask shape: [batch, num_heads_or_1, seq_len, kv_len]
            modified_mask = mask.clone()
            kv_len = modified_mask.shape[-1]
            
            # Apply bias to each target position
            for pos, bias in position_biases.items():
                if pos < kv_len:
                    modified_mask[:, :, :, pos] = modified_mask[:, :, :, pos] + bias
            
            # Return modified kwargs/args
            if 'attention_mask' in kwargs:
                new_kwargs = dict(kwargs)
                new_kwargs['attention_mask'] = modified_mask
                return args, new_kwargs
            else:
                new_args = list(args)
                new_args[1] = modified_mask
                return tuple(new_args), kwargs
        
        return hook
    
    # Register hooks on decoder layers
    for layer_idx in target_layers:
        layer = intervention_manager._get_layer(layer_idx)
        try:
            hook = layer.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True)
        except TypeError:
            hook = layer.register_forward_pre_hook(make_hook(layer_idx))
        intervention_manager.hooks.append(hook)


def get_baseline_distribution_at_step(
    model,
    tokenizer,
    prompt_text: str,
    forced_prefix_ids: List[int]
) -> List[Dict]:
    """
    Get the baseline (no intervention) next-token distribution after forcing a prefix.
    
    This shows what the original model would predict given the same prefix
    that the intervened model generated.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The original prompt
        forced_prefix_ids: Token IDs to force before getting distribution
    
    Returns:
        List of top-10 tokens with probabilities
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    
    # Append forced prefix
    if forced_prefix_ids:
        prefix_tensor = torch.tensor([forced_prefix_ids], device=device)
        input_ids = torch.cat([input_ids, prefix_tensor], dim=1)
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits[0, -1, :]
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        top_probs, top_indices = torch.topk(probs, 10)
        top_k_tokens = [
            {
                "token_id": int(idx),
                "token_text": tokenizer.decode([int(idx)]),
                "prob": float(top_probs[i]),
                "log_prob": float(log_probs[idx])
            }
            for i, idx in enumerate(top_indices.tolist())
        ]
    
    return top_k_tokens


def generate_with_scaling_from_prefix(
    model,
    tokenizer,
    prompt_text: str,
    prefix_token_ids: List[int],
    overshadower_positions: List[int],
    overshadowee_positions: List[int],
    overshadower_scale: float,
    overshadowee_scale: float,
    target_layers: Optional[List[int]] = None,
    max_new_tokens: int = 100,
    method: str = DEFAULT_METHOD,
) -> Tuple[str, List[int], float, List[List[Dict]]]:
    """
    Generate sequence with intervention, starting from a given prefix.
    
    This is used for "re-generation from hallucination" - it keeps the correct
    prefix (tokens before the hallucination) and regenerates from there with
    interventions applied.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_text: The original prompt
        prefix_token_ids: Token IDs to keep as prefix (the correct part before hallucination)
        overshadower_positions: Prompt positions to apply overshadower intervention
        overshadowee_positions: Prompt positions to apply overshadowee intervention
        overshadower_scale: Scale factor for overshadowers (typically < 1)
        overshadowee_scale: Scale factor for overshadowees (typically > 1)
        target_layers: Layers to apply intervention (default: dynamic)
        max_new_tokens: Maximum NEW tokens to generate (after prefix)
        method: "bias" (default) or "kappa" (position-deconfounded).
    
    Returns:
        generated_text, generated_ids, total_log_prob, per_step_top_k
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    prompt_length = input_ids.shape[1]
    
    # Append prefix to input
    if prefix_token_ids:
        prefix_tensor = torch.tensor([prefix_token_ids], device=device)
        input_ids = torch.cat([input_ids, prefix_tensor], dim=1)
    
    # Create intervention manager and set up combined scaling
    intervention_manager = InterventionManager(model, tokenizer)
    
    # Use dynamic target layers if not specified
    if target_layers is None:
        target_layers = intervention_manager.get_default_target_layers()
        print(f"[generate_with_scaling_from_prefix] Using target layers: {target_layers}")
    
    # Build combined scale mask for all positions
    position_scales = {}
    for pos in overshadower_positions:
        position_scales[pos] = overshadower_scale
    for pos in overshadowee_positions:
        position_scales[pos] = overshadowee_scale  # Overshadowee scale overwrites if overlap
    
    # Set up multi-position scaling (bias or kappa per `method`)
    print(f"[generate_with_scaling_from_prefix] Intervention method: {method}")
    _setup_multi_position_scaling(intervention_manager, position_scales, target_layers, method=method)
    
    # Start with prefix as part of generated IDs (so output includes the full sequence)
    generated_ids = list(prefix_token_ids)
    total_log_prob = 0.0
    per_step_top_k = []  # Store top-10 at each NEW step
    current_ids = input_ids
    
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.convert_tokens_to_ids('</s>')
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            
            # Get top-10 tokens at this step
            top_probs, top_indices = torch.topk(probs, 10)
            top_k_tokens = [
                {
                    "token_id": int(idx),
                    "token_text": tokenizer.decode([int(idx)]),
                    "prob": float(top_probs[i]),
                    "log_prob": float(log_probs[idx])
                }
                for i, idx in enumerate(top_indices.tolist())
            ]
            per_step_top_k.append(top_k_tokens)
            
            # Greedy selection
            next_token_id = logits.argmax().item()
            next_log_prob = log_probs[next_token_id].item()
            
            generated_ids.append(next_token_id)
            total_log_prob += next_log_prob
            
            if next_token_id == eos_token_id:
                break
            
            current_ids = torch.cat([current_ids, torch.tensor([[next_token_id]], device=device)], dim=1)
    
    intervention_manager.clear_hooks()
    
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, total_log_prob, per_step_top_k

# =============================================================================
# CONTRASTIVE DECODING GENERATION (sequential two-pass, cache-free)
# =============================================================================

def generate_contrastive_from_prefix(
    model,
    tokenizer,
    prompt_text: str,
    prefix_token_ids: List[int],
    overshadower_positions: List[int],
    overshadowee_positions: List[int],
    overshadower_scale: float = CONTRASTIVE_DEFAULT_KAPPA,
    overshadowee_scale: float = CONTRASTIVE_DEFAULT_OVERSHADOWEE_KAPPA,
    alpha: float = CONTRASTIVE_DEFAULT_ALPHA,
    tau: float = CONTRASTIVE_DEFAULT_TAU,
    gate_temp: float = CONTRASTIVE_DEFAULT_GATE_TEMP,
    intervention_steps: int = CONTRASTIVE_DEFAULT_INTERVENTION_STEPS,
    target_layers: Optional[List[int]] = None,
    max_new_tokens: int = 100,
    method: str = METHOD_KAPPA,
) -> Tuple[str, List[int], float, List[List[Dict]]]:
    """
    Contrastive "redistribution" generation from a prefix (Option A: sequential
    two forwards per step, cache-free).

    Rather than GENERATING from the intervened (kappa'd) model -- which corrupts
    the forward pass and garbles output -- this uses the intervened model only as
    a *signal* to redistribute probability among the healthy base model's tokens.
    The objective is: amplify tokens whose probability rose under kappa, dampen
    tokens whose probability fell, and LEAVE UNCHANGED tokens that did not move.

    Per intervened step, in LOG-PROB space:

        logp_base  = log_softmax(clean forward)            # kappa OFF
        logp_kappa = log_softmax(kappa forward, same ctx)  # kappa ON
        delta      = logp_kappa - logp_base                # per-token shift
        adjusted   = logp_base + alpha * gate(delta)       # redistribute
        next_token = argmax(adjusted)

    where gate(delta) = delta * sigmoid((|delta| - tau)/gate_temp) is a SMOOTH
    dead zone (see _smooth_gate): tokens with |delta| << tau contribute ~0 (they
    didn't depend on the overshadowing relationship -- grammar, fluency, common
    sense -- so they keep their healthy base value), while tokens with |delta| >>
    tau get the full shift. This REPLACES the old adaptive-plausibility mask: no
    token is deleted from the candidate set; instead, unmoved tokens pass through
    unchanged and only the tokens kappa actually moved are re-scored. The dead
    zone -- not truncation -- is what prevents tail garbage from winning (an
    unmoved tail token keeps its tiny base log-prob and never tops the argmax).

    Sign convention: delta > 0 means kappa raised the token (it was being
    SUPPRESSED by the overshadower -> an overshadowee/correct-aligned token, which
    we amplify). delta < 0 means kappa lowered it (it was being PROPPED UP by the
    overshadower -> a hallucination-aligned token, which we dampen).

    Scope (intervention_steps): the redistribution is applied only to the FIRST
    `intervention_steps` tokens after the prefix (default 1: just the
    hallucination-commit token). Every step after that is generated CLEAN -- a
    single base forward, no second pass, no adjustment -- so the model is fully
    healthy and its downstream reasoning is preserved. This is the surgical
    "fix the first hallucinated token, then let the model continue normally"
    strategy (cf. confidence-driven contrastive decoding: intervene only at the
    uncertain commit step, leave the rest standard).

    Two-pass mechanics with the kappa monkey-patch
    ----------------------------------------------
    The kappa intervention is installed ONCE up front via
    _setup_multi_position_scaling(method="kappa"), which patches
    apply_rotary_pos_emb in the relevant module globals. We then flip it on/off
    per forward with intervention_manager._swap_kappa(active), pointing the
    patched globals dict at either the patched closure (ON) or the cached pristine
    original (OFF). No re-registration, no kappa^N compounding.

    Cache-free: we recompute the full context each step and read logits[0, -1].
    O(L^2) but removes any chance of intervened keys polluting a base pass's KV
    cache. With the prompt cap and ~100 new tokens this is acceptable, and only
    the first `intervention_steps` steps pay the double-forward cost.

    Args mirror generate_with_scaling_from_prefix, plus:
        alpha:    redistribution strength. 0 == pure base (no effect); 1 == apply
                  the full gated shift; >1 extrapolates.
        tau:      dead-zone half-width in nats. Larger tau == more tokens treated
                  as "unmoved" == more conservative (closer to baseline).
        gate_temp: smoothness of the dead-zone ramp in nats (smaller == sharper).
        intervention_steps: number of first post-prefix steps to intervene on
                  (default 1). Steps beyond this are generated clean.

    Returns:
        generated_text, generated_ids, total_log_prob, per_step_top_k
        For intervened steps, per_step_top_k reports the tokens kappa MOVED,
        ranked by |delta|, each annotated with its delta (the log-prob shift),
        its base log-prob, and its adjusted log-prob -- so the UI can surface
        exactly which tokens were amplified/dampened. For clean steps it reports
        the ordinary top tokens (delta = 0).
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    # Append the preserved prefix (the correct part before the hallucination).
    if prefix_token_ids:
        prefix_tensor = torch.tensor([prefix_token_ids], device=device)
        input_ids = torch.cat([input_ids, prefix_tensor], dim=1)

    intervention_manager = InterventionManager(model, tokenizer)

    if target_layers is None:
        target_layers = intervention_manager.get_default_target_layers()
        print(f"[generate_contrastive_from_prefix] Using target layers: {target_layers}")

    # Build per-position scale dict (overshadowees overwrite overshadowers on overlap,
    # matching generate_with_scaling_from_prefix semantics).
    position_scales = {}
    for pos in overshadower_positions:
        position_scales[pos] = overshadower_scale
    for pos in overshadowee_positions:
        position_scales[pos] = overshadowee_scale

    print(f"[generate_contrastive_from_prefix] method={method} alpha={alpha} tau={tau} "
          f"gate_temp={gate_temp} intervention_steps={intervention_steps} "
          f"overshadower_scale={overshadower_scale} overshadowee_scale={overshadowee_scale}")

    # Install the intervention ONCE. For kappa this patches apply_rotary_pos_emb;
    # for bias it registers mask pre-hooks.
    _setup_multi_position_scaling(intervention_manager, position_scales, target_layers, method=method)

    is_kappa = (method == METHOD_KAPPA)
    # For kappa we leave the patch installed and toggle with _swap_kappa.
    # Start in the OFF state so the first base pass is clean.
    if is_kappa:
        intervention_manager._swap_kappa(active=False)

    generated_ids = list(prefix_token_ids)
    total_log_prob = 0.0
    per_step_top_k = []
    current_ids = input_ids

    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.convert_tokens_to_ids('</s>')

    def _base_forward(ids):
        """Clean forward (kappa OFF / bias hooks removed)."""
        if is_kappa:
            intervention_manager._swap_kappa(active=False)
            return model(ids).logits[0, -1, :].float()
        else:
            # bias: ensure no hooks for the base pass
            saved_position_scales = position_scales
            intervention_manager.clear_hooks()
            out = model(ids).logits[0, -1, :].float()
            # re-install bias hooks for the next intervened pass
            _setup_multi_position_scaling(
                intervention_manager, saved_position_scales, target_layers, method=method
            )
            return out

    def _kappa_forward(ids):
        """Intervened forward (kappa ON / bias hooks present)."""
        if is_kappa:
            intervention_manager._swap_kappa(active=True)
            out = model(ids).logits[0, -1, :].float()
            intervention_manager._swap_kappa(active=False)
            return out
        else:
            # bias hooks are already installed (see _base_forward re-install)
            return model(ids).logits[0, -1, :].float()

    try:
        with torch.no_grad():
            for step in range(max_new_tokens):
                intervene_this_step = (step < intervention_steps)

                # --- Pass 1: base (clean) ---
                z_base = _base_forward(current_ids)
                logp_base = F.log_softmax(z_base, dim=-1)

                if intervene_this_step:
                    # --- Pass 2: kappa intervened, SAME context ---
                    z_kappa = _kappa_forward(current_ids)
                    logp_kappa = F.log_softmax(z_kappa, dim=-1)

                    # Per-token log-prob shift under kappa.
                    delta = logp_kappa - logp_base

                    # Smooth dead zone: only tokens that genuinely moved get the
                    # shift; unmoved tokens (|delta| << tau) pass through at their
                    # base value. Amplify delta>0 (suppressed/correct-aligned),
                    # dampen delta<0 (propped-up/halluc-aligned).
                    gated = _smooth_gate(delta, tau, gate_temp)
                    adjusted_logp = logp_base + alpha * gated

                    # Greedy pick on the redistributed distribution. No masking:
                    # the dead zone, not truncation, keeps tail garbage from
                    # winning (unmoved tail tokens keep their tiny base log-prob).
                    next_token_id = int(torch.argmax(adjusted_logp).item())
                    # Report value: re-normalize adjusted log-probs for display.
                    disp_logp = F.log_softmax(adjusted_logp, dim=-1)
                    next_log_prob = float(disp_logp[next_token_id].item())

                    # --- Build the "moved tokens" report, ranked by |delta| ---
                    # Surface exactly which tokens kappa amplified / dampened.
                    abs_delta = delta.abs()
                    kk = min(10, int(abs_delta.numel()))
                    _, moved_idx = torch.topk(abs_delta, kk)

                    def _finite(x: float) -> float:
                        if x != x or x == float("-inf") or x == float("inf"):
                            return -1e30
                        return x

                    top_k_tokens = []
                    for idx in moved_idx.tolist():
                        d = float(delta[idx].item())
                        top_k_tokens.append({
                            "token_id": int(idx),
                            "token_text": tokenizer.decode([int(idx)]),
                            # 'prob' / 'log_prob' kept for UI compatibility: these
                            # are the ADJUSTED (post-redistribution) values.
                            "prob": float(disp_logp[idx].exp().item()),
                            "log_prob": _finite(float(disp_logp[idx].item())),
                            # Extra diagnostics the redistribution view can show:
                            "delta": _finite(d),                       # logp shift under kappa
                            "base_log_prob": _finite(float(logp_base[idx].item())),
                            "direction": "amplified" if d > 0 else ("dampened" if d < 0 else "flat"),
                        })
                    per_step_top_k.append(top_k_tokens)
                else:
                    # --- Clean step: single forward, ordinary greedy, no kappa ---
                    next_token_id = int(torch.argmax(logp_base).item())
                    next_log_prob = float(logp_base[next_token_id].item())

                    top_probs, top_indices = torch.topk(logp_base.exp(), 10)
                    top_k_tokens = [
                        {
                            "token_id": int(idx),
                            "token_text": tokenizer.decode([int(idx)]),
                            "prob": float(top_probs[i]),
                            "log_prob": float(logp_base[idx].item()),
                            "delta": 0.0,
                            "base_log_prob": float(logp_base[idx].item()),
                            "direction": "flat",
                        }
                        for i, idx in enumerate(top_indices.tolist())
                    ]
                    per_step_top_k.append(top_k_tokens)

                generated_ids.append(next_token_id)
                total_log_prob += next_log_prob

                if next_token_id == eos_token_id:
                    break

                current_ids = torch.cat(
                    [current_ids, torch.tensor([[next_token_id]], device=device)], dim=1
                )
    finally:
        # Always tear down -- restores pristine apply_rotary_pos_emb (kappa) or
        # removes bias hooks, even if a forward raised.
        intervention_manager.clear_hooks()

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, total_log_prob, per_step_top_k