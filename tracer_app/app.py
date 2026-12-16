"""
Flask Backend for Overshadowing Attribution Visualization

This server:
1. Loads the OLMo model once at startup
2. Serves the web interface
3. Handles prompt generation and attribution requests via API
4. Delegates intervention logic to intervention.py

Run with: python server.py --port 8888
For long generations, use waitress: pip install waitress
"""

import os
import sys
import json
import threading
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Import intervention module
from intervention import (
    generate_greedy,
    compute_attributions,
    result_to_dict,
    generate_with_scaling,
    generate_with_scaling_from_prefix,
    generate_contrastive_from_prefix,
    get_baseline_distribution_at_step,
    DEFAULT_SCALE_FACTORS,
    CONTRASTIVE_DEFAULT_KAPPA,
    CONTRASTIVE_DEFAULT_OVERSHADOWEE_KAPPA,
    CONTRASTIVE_DEFAULT_ALPHA,
    CONTRASTIVE_DEFAULT_TAU,
    CONTRASTIVE_DEFAULT_GATE_TEMP,
    CONTRASTIVE_DEFAULT_INTERVENTION_STEPS,
)

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Configuration
MAX_NEW_TOKENS_DEFAULT = 1000
MAX_NEW_TOKENS_LIMIT = 3000

# =============================================================================
# GLOBAL ERROR HANDLERS
# =============================================================================

@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": "Bad request", "details": str(e)}), 400

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found", "details": str(e)}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error", "details": str(e)}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    traceback.print_exc()
    return jsonify({"error": "Unexpected error", "details": str(e)}), 500


# =============================================================================
# GLOBAL STATE
# =============================================================================

model = None
tokenizer = None
model_loading = False
model_loaded = False

progress_data = {
    "status": "idle",
    "current": 0,
    "total": 0,
    "message": ""
}

# Cache for analysis results
cached_prompt = None
cached_response = None
cached_prompt_tokens = None
cached_response_tokens = None

# Cache for scaled generation
scaled_cache = {
    "prompt": None,
    "generated_ids": None,
    "per_step_top_k": None
}

# Cache for async attribution results
attribution_result_cache = {
    "status": "idle",      # "idle" | "running" | "complete" | "error"
    "result": None,
    "error": None
}

# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model():
    """Load the model and tokenizer."""
    global model, tokenizer, model_loading, model_loaded
    
    if model_loaded or model_loading:
        return
    
    model_loading = True
    progress_data["status"] = "loading_model"
    progress_data["message"] = "Loading model... This may take a few minutes."
    
    print("Loading model...")
    model_name = "allenai/OLMo-2-1124-7B" #    Qwen/Qwen2.5-7B-Instruct
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    ).eval()
    
    model_loaded = True
    model_loading = False
    progress_data["status"] = "idle"
    progress_data["message"] = "Model loaded successfully!"
    print("Model loaded successfully!")


# =============================================================================
# ROUTES
# =============================================================================

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    """Get current model and processing status."""
    return jsonify({
        "model_loaded": model_loaded,
        "model_loading": model_loading,
        "progress": progress_data
    })


@app.route('/api/model_info')
def get_model_info():
    """Get information about the loaded model."""
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400
    
    from intervention import InterventionManager
    
    try:
        manager = InterventionManager(model, tokenizer)
        target_layers = manager.get_default_target_layers()
        
        return jsonify({
            "model_name": getattr(model.config, '_name_or_path', 'unknown'),
            "num_layers": manager.num_layers,
            "layer_accessor": manager._layer_accessor,
            "attn_accessor": manager._attn_accessor,
            "default_target_layers": target_layers,
            "vocab_size": getattr(model.config, 'vocab_size', None),
            "hidden_size": getattr(model.config, 'hidden_size', None),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/load_model', methods=['POST'])
def api_load_model():
    """Trigger model loading."""
    if not model_loaded and not model_loading:
        thread = threading.Thread(target=load_model)
        thread.start()
    return jsonify({"status": "loading"})


@app.route('/api/generate', methods=['POST'])
def api_generate():
    """Generate model response synchronously."""
    global cached_prompt, cached_response, cached_prompt_tokens, cached_response_tokens
    
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400
    
    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400
    
    prompt = data.get('prompt', '')
    max_new_tokens = min(
        int(data.get('max_new_tokens', MAX_NEW_TOKENS_DEFAULT)),
        MAX_NEW_TOKENS_LIMIT
    )
    
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400
    
    try:
        progress_data["status"] = "generating"
        progress_data["message"] = f"Generating (max {max_new_tokens} tokens)..."
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        response_text, response_ids, total_log_prob = generate_greedy(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens
        )
        
        prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompt_tokens = [
            {"id": int(tid), "text": tokenizer.decode([int(tid)])}
            for tid in prompt_token_ids
        ]
        
        response_tokens = [
            {"id": int(tid), "text": tokenizer.decode([int(tid)])}
            for tid in response_ids
        ]
        
        cached_prompt = prompt
        cached_response = response_text
        cached_prompt_tokens = prompt_tokens
        cached_response_tokens = response_tokens
        
        progress_data["status"] = "idle"
        progress_data["message"] = "Generation complete"
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return jsonify({
            "prompt": prompt,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "total_log_prob": total_log_prob
        })
        
    except Exception as e:
        progress_data["status"] = "error"
        progress_data["message"] = str(e)
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500


@app.route('/api/compute_attributions', methods=['POST'])
def api_compute_attributions():
    """Start attribution computation in a background thread and return immediately."""
    global attribution_result_cache

    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400

    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    highlighted_indices = data.get('highlighted_indices', [])
    scale_factors_str = data.get('scale_factors', '0.3,3.0')

    if not highlighted_indices:
        return jsonify({"error": "No tokens highlighted"}), 400

    if cached_prompt is None or cached_response_tokens is None:
        return jsonify({"error": "No cached data. Generate first."}), 400

    if attribution_result_cache["status"] == "running":
        return jsonify({"error": "Attribution already running"}), 400

    try:
        scale_factors = [float(s.strip()) for s in scale_factors_str.split(',')]
    except ValueError as e:
        return jsonify({"error": f"Invalid scale factors: {e}"}), 400

    # Snapshot the inputs the thread will use
    snap_prompt = cached_prompt
    snap_prompt_tokens = cached_prompt_tokens
    snap_response_tokens = cached_response_tokens

    attribution_result_cache["status"] = "running"
    attribution_result_cache["result"] = None
    attribution_result_cache["error"] = None

    def progress_callback(current, total, message):
        progress_data["status"] = "computing"
        progress_data["current"] = current
        progress_data["total"] = total
        progress_data["message"] = message

    def worker():
        global attribution_result_cache
        try:
            result = compute_attributions(
                model=model,
                tokenizer=tokenizer,
                prompt_text=snap_prompt,
                prompt_tokens=snap_prompt_tokens,
                response_tokens=snap_response_tokens,
                highlighted_indices=highlighted_indices,
                scale_factors=scale_factors,
                target_layers=None,
                progress_callback=progress_callback,
                method=data.get("method", "bias"),
            )
            attribution_result_cache["result"] = result_to_dict(result)
            attribution_result_cache["status"] = "complete"
            progress_data["status"] = "idle"
            progress_data["message"] = "Attribution complete"
        except Exception as e:
            import traceback
            traceback.print_exc()
            attribution_result_cache["error"] = str(e)
            attribution_result_cache["status"] = "error"
            progress_data["status"] = "error"
            progress_data["message"] = str(e)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"status": "started"})


@app.route('/api/attribution_result')
def api_attribution_result():
    """Poll for the result of the last attribution computation."""
    return jsonify({
        "status": attribution_result_cache["status"],
        "result": attribution_result_cache["result"],
        "error": attribution_result_cache["error"],
    })

@app.route('/api/progress')
def get_progress():
    """Get current progress."""
    return jsonify(progress_data)


@app.route('/api/generate_scaled', methods=['POST'])
def api_generate_scaled():
    """Generate with scaling applied synchronously."""
    global scaled_cache
    
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400
    
    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400
    
    overshadower_positions = data.get('overshadower_positions', [])
    overshadowee_positions = data.get('overshadowee_positions', [])
    overshadower_scale = float(data.get('overshadower_scale', 0.3))
    overshadowee_scale = float(data.get('overshadowee_scale', 3.0))
    max_new_tokens = min(
        int(data.get('max_new_tokens', MAX_NEW_TOKENS_DEFAULT)),
        MAX_NEW_TOKENS_LIMIT
    )
    
    if cached_prompt is None:
        return jsonify({"error": "No prompt cached. Generate first."}), 400
    
    try:
        progress_data["status"] = "generating_scaled"
        progress_data["message"] = f"Generating with scaling (max {max_new_tokens} tokens)..."
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        generated_text, generated_ids, total_log_prob, per_step_top_k = generate_with_scaling(
            model=model,
            tokenizer=tokenizer,
            prompt_text=cached_prompt,
            overshadower_positions=overshadower_positions,
            overshadowee_positions=overshadowee_positions,
            overshadower_scale=overshadower_scale,
            overshadowee_scale=overshadowee_scale,
            max_new_tokens=max_new_tokens,
            method=data.get("method", "bias"),
        )
        
        response_tokens = [
            {"id": int(tid), "text": tokenizer.decode([int(tid)])}
            for tid in generated_ids
        ]
        
        scaled_cache = {
            "prompt": cached_prompt,
            "generated_ids": generated_ids,
            "per_step_top_k": per_step_top_k,
            "prefix_length": 0  # No prefix for regular scaled generation
        }
        
        
        progress_data["status"] = "idle"
        progress_data["message"] = "Scaled generation complete"
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return jsonify({
            "generated_text": generated_text,
            "response_tokens": response_tokens,
            "total_log_prob": total_log_prob,
            "num_tokens": len(generated_ids)
        })
        
    except Exception as e:
        progress_data["status"] = "error"
        progress_data["message"] = str(e)
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500


@app.route('/api/generate_from_hallucination', methods=['POST'])
def api_generate_from_hallucination():
    """
    Generate with scaling, starting from a prefix (the correct part before hallucination).
    This keeps the good prefix and regenerates from there with interventions applied.
    """
    global scaled_cache
    
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400
    
    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400
    
    prefix_token_ids = data.get('prefix_token_ids', [])
    overshadower_positions = data.get('overshadower_positions', [])
    overshadowee_positions = data.get('overshadowee_positions', [])
    overshadower_scale = float(data.get('overshadower_scale', 0.3))
    overshadowee_scale = float(data.get('overshadowee_scale', 3.0))
    max_new_tokens = min(
        int(data.get('max_new_tokens', MAX_NEW_TOKENS_DEFAULT)),
        MAX_NEW_TOKENS_LIMIT
    )
    
    if cached_prompt is None:
        return jsonify({"error": "No prompt cached. Generate first."}), 400
    
    try:
        progress_data["status"] = "generating_scaled"
        progress_data["message"] = f"Re-generating from hallucination point (max {max_new_tokens} tokens)..."
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        generated_text, generated_ids, total_log_prob, per_step_top_k = generate_with_scaling_from_prefix(
            model=model,
            tokenizer=tokenizer,
            prompt_text=cached_prompt,
            prefix_token_ids=prefix_token_ids,
            overshadower_positions=overshadower_positions,
            overshadowee_positions=overshadowee_positions,
            overshadower_scale=overshadower_scale,
            overshadowee_scale=overshadowee_scale,
            max_new_tokens=max_new_tokens,
            method=data.get("method", "bias"),
        )
        
        response_tokens = [
            {"id": int(tid), "text": tokenizer.decode([int(tid)])}
            for tid in generated_ids
        ]
        
        scaled_cache = {
            "prompt": cached_prompt,
            "generated_ids": generated_ids,
            "per_step_top_k": per_step_top_k,
            "prefix_length": len(prefix_token_ids)  # Track prefix length for distribution indexing
        }
        
        progress_data["status"] = "idle"
        progress_data["message"] = "Re-generation complete"
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return jsonify({
            "generated_text": generated_text,
            "response_tokens": response_tokens,
            "total_log_prob": total_log_prob,
            "num_tokens": len(generated_ids),
            "prefix_length": len(prefix_token_ids)
        })
        
    except Exception as e:
        progress_data["status"] = "error"
        progress_data["message"] = str(e)
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500


@app.route('/api/generate_contrastive', methods=['POST'])
def api_generate_contrastive():
    """
    Contrastive-decoding generation (Option A: sequential two-pass, cache-free).

    Defaults to "generate from hallucination" behavior: it keeps the correct
    prefix (tokens before the selected hallucination) and re-generates from there,
    but instead of generating from the corrupted kappa pass, it uses the kappa
    pass only to re-rank the healthy base model's choices (contrastive decoding
    with adaptive plausibility). This preserves fluency/reasoning while voting
    against the overshadowed continuation.

    Accepts alpha (extrapolation strength) and beta (plausibility threshold).
    Kappa scale factors default to the hardcoded module constants but can be
    overridden via overshadower_scale / overshadowee_scale if provided.
    """
    global scaled_cache

    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400

    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    prefix_token_ids = data.get('prefix_token_ids', [])
    overshadower_positions = data.get('overshadower_positions', [])
    overshadowee_positions = data.get('overshadowee_positions', [])
    overshadower_scale = float(data.get('overshadower_scale', CONTRASTIVE_DEFAULT_KAPPA))
    overshadowee_scale = float(data.get('overshadowee_scale', CONTRASTIVE_DEFAULT_OVERSHADOWEE_KAPPA))

    # alpha / beta come from the UI as strings; fall back to defaults on
    # empty/invalid input.
    def _parse_float(val, default):
        try:
            if val is None or val == "":
                return default
            return float(val)
        except (TypeError, ValueError):
            return default

    alpha = _parse_float(data.get('alpha'), CONTRASTIVE_DEFAULT_ALPHA)
    tau = _parse_float(data.get('tau'), CONTRASTIVE_DEFAULT_TAU)
    gate_temp = _parse_float(data.get('gate_temp'), CONTRASTIVE_DEFAULT_GATE_TEMP)

    def _parse_int(val, default):
        try:
            if val is None or val == "":
                return default
            return max(0, int(val))
        except (TypeError, ValueError):
            return default

    intervention_steps = _parse_int(
        data.get('intervention_steps'), CONTRASTIVE_DEFAULT_INTERVENTION_STEPS
    )

    max_new_tokens = min(
        int(data.get('max_new_tokens', MAX_NEW_TOKENS_DEFAULT)),
        MAX_NEW_TOKENS_LIMIT
    )

    if cached_prompt is None:
        return jsonify({"error": "No prompt cached. Generate first."}), 400

    try:
        progress_data["status"] = "generating_scaled"
        progress_data["message"] = (
            f"Contrastive redistribution from hallucination point "
            f"(alpha={alpha}, tau={tau}, steps={intervention_steps}, max {max_new_tokens} tokens)..."
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        generated_text, generated_ids, total_log_prob, per_step_top_k = generate_contrastive_from_prefix(
            model=model,
            tokenizer=tokenizer,
            prompt_text=cached_prompt,
            prefix_token_ids=prefix_token_ids,
            overshadower_positions=overshadower_positions,
            overshadowee_positions=overshadowee_positions,
            overshadower_scale=overshadower_scale,
            overshadowee_scale=overshadowee_scale,
            alpha=alpha,
            tau=tau,
            gate_temp=gate_temp,
            intervention_steps=intervention_steps,
            max_new_tokens=max_new_tokens,
            method=data.get("method", "kappa"),
        )

        response_tokens = [
            {"id": int(tid), "text": tokenizer.decode([int(tid)])}
            for tid in generated_ids
        ]

        scaled_cache = {
            "prompt": cached_prompt,
            "generated_ids": generated_ids,
            "per_step_top_k": per_step_top_k,
            "prefix_length": len(prefix_token_ids)
        }

        progress_data["status"] = "idle"
        progress_data["message"] = "Contrastive generation complete"

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return jsonify({
            "generated_text": generated_text,
            "response_tokens": response_tokens,
            "total_log_prob": total_log_prob,
            "num_tokens": len(generated_ids),
            "prefix_length": len(prefix_token_ids)
        })

    except Exception as e:
        progress_data["status"] = "error"
        progress_data["message"] = str(e)
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500


@app.route('/api/get_distributions', methods=['POST'])
def api_get_distributions():
    """Get token distributions for a specific step."""
    if not model_loaded:
        return jsonify({"error": "Model not loaded"}), 400
    
    data = request.json
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400
    
    step = data.get('step', 0)
    
    if scaled_cache["generated_ids"] is None:
        return jsonify({"error": "No scaled generation cached."}), 400
    
    if step < 0 or step >= len(scaled_cache["generated_ids"]):
        return jsonify({"error": f"Invalid step {step}"}), 400
    
    try:
        # Get prefix length (0 for regular scaled generation, >0 for generate_from_hallucination)
        prefix_length = scaled_cache.get("prefix_length", 0)
        
        # For tokens in the prefix, we don't have per_step_top_k data
        if step < prefix_length:
            return jsonify({
                "step": step,
                "actual_token": {
                    "id": scaled_cache["generated_ids"][step], 
                    "text": tokenizer.decode([scaled_cache["generated_ids"][step]])
                },
                "intervened_distribution": None,
                "baseline_distribution": None,
                "is_prefix": True,
                "message": "This token is part of the preserved prefix (not regenerated)"
            })
        
        # Adjust step for per_step_top_k indexing (subtract prefix length)
        top_k_index = step - prefix_length
        
        if top_k_index >= len(scaled_cache["per_step_top_k"]):
            return jsonify({"error": f"Invalid step {step} (top_k_index {top_k_index} out of range)"}), 400
        
        intervened_dist = scaled_cache["per_step_top_k"][top_k_index]
        prefix_ids = scaled_cache["generated_ids"][:step]
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        baseline_dist = get_baseline_distribution_at_step(
            model=model,
            tokenizer=tokenizer,
            prompt_text=scaled_cache["prompt"],
            forced_prefix_ids=prefix_ids
        )
        
        actual_token_id = scaled_cache["generated_ids"][step]
        actual_token_text = tokenizer.decode([actual_token_id])
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Defense-in-depth: a distribution cached from an older generation (or any
        # masked-token path) may contain non-finite floats (-inf log_prob), which
        # Flask's jsonify renders as `-Infinity` -- invalid JSON that breaks the
        # client parser ("No number after minus sign"). Scrub them to finite
        # values before serializing. Filters out fully-masked (prob==0) entries.
        import math as _math

        def _sanitize_dist(dist):
            if not dist:
                return dist
            cleaned = []
            for entry in dist:
                lp = entry.get("log_prob")
                pr = entry.get("prob")
                if lp is None or not _math.isfinite(lp):
                    entry = dict(entry)
                    entry["log_prob"] = -1e30
                if pr is not None and not _math.isfinite(pr):
                    entry["prob"] = 0.0
                cleaned.append(entry)
            return cleaned

        intervened_dist = _sanitize_dist(intervened_dist)
        baseline_dist = _sanitize_dist(baseline_dist)

        return jsonify({
            "step": step,
            "actual_token": {"id": actual_token_id, "text": actual_token_text},
            "intervened_distribution": intervened_dist,
            "baseline_distribution": baseline_dist,
            "is_prefix": False
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"error": str(e)}), 500


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--timeout', type=int, default=600, help='Request timeout in seconds')
    parser.add_argument('--preload', action='store_true', help='Load model before starting server')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Overshadowing Visualization Server")
    print("=" * 60)
    print(f"Running on http://{args.host}:{args.port}")
    print(f"Request timeout: {args.timeout}s")
    print("")
    
    # Preload model in main thread to avoid signal issues with trust_remote_code
    if args.preload:
        print("Preloading model in main thread (avoids signal errors)...")
        load_model()
    else:
        print("Model will be loaded when you click 'Load Model' in the UI")
        print("NOTE: For OLMo models with trust_remote_code, use --preload flag")
    
    print("")
    print("For production with long timeouts, use:")
    print(f"  pip install waitress")
    print(f"  # Then restart this script")
    print("=" * 60)
    
    # Use waitress for better timeout handling if available
    try:
        from waitress import serve
        print("Using Waitress server (better timeout handling)")
        serve(app, host=args.host, port=args.port, channel_timeout=args.timeout)
    except ImportError:
        print("Using Flask dev server (install waitress for better timeout: pip install waitress)")
        app.run(host=args.host, port=args.port, debug=False, threaded=True)