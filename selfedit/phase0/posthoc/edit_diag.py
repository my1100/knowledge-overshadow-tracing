"""Where do the unit mask's misses and breaks come from? (confirm split; existing records only)"""
import sys
from collections import Counter

sys.path.insert(0, "/blue/schroedern/mariey.upenn/selfedit/phase0")
sys.path.insert(0, "/blue/schroedern/mariey.upenn/selfedit/phase0/posthoc")
import ideas4_eval as I  # noqa: E402
import licmask_eval as E  # noqa: E402

rows = [r for r in I.load() if r["split"] == "confirm"]
ok = lambda a, r: E.ok(a, r["it"]["aliases"])
pok = lambda a, r: E.ok(a, r["it"].get("p_aliases") or [])
oracle = lambda r: E.answer(r, [i for i, m in enumerate(r["mentions"]) if m["role"] == "P"], guard=False)
arms = {
    "unit-mask": lambda r: I.g(r, r["x"]["unit_mask"]),
    "oracle(name)": oracle,
    "mask-all-ctx": lambda r: I.g(r, r["x"]["bare"]),
    "PEM-rc": lambda r: E.answer(r, E.arm_sets(r, 2.0, lambda m: m["rc"] >= 0.5)),
}

print("## A. Attention masking vs deleting the text (all context hidden vs bare question asked alone)")
for fam in ("dist", "inq", "neg", "mism", "implied", "mixed", "stated", "dist_unk"):
    xs = [r for r in rows if r["fam"] == fam]
    c = Counter((ok(r["it"]["bare"], r), ok(r["x"]["bare"], r)) for r in xs)
    same = sum(I.eq(r["it"]["bare"], r["x"]["bare"]) or (ok(r["it"]["bare"], r) and ok(r["x"]["bare"], r)) for r in xs)
    print(f"- {fam}: n={len(xs)}; same answer {same}; deletion right & mask wrong {c[(True, False)]}; "
          f"deletion wrong & mask right {c[(False, True)]}; known_bare {sum(r['it']['known_bare'] for r in xs)}")

print("\n## B. Overshadowed prompts the unit mask leaves unfixed")
for cat in ("overshadowed", "mixed overshadowed"):
    xs = [r for r in rows if r["cat"] == cat and r["fam"] in ("dist", "inq", "mixed")]
    bad = [r for r in xs if not ok(arms["unit-mask"](r), r)]
    print(f"\n{cat}: {len(bad)}/{len(xs)} unfixed")
    for r in bad:
        pu = [(c["role"], round(c["p"], 2)) for c in r["x"]["ctx"]]
        a = arms["unit-mask"](r)
        print(f"- [{r['fam']}] P unit hidden={any(c['role'] == 'P' and c['p'] < 0.5 for c in r['x']['ctx'])} units={pu} | "
              f"unit-mask {a!r} ({'partner' if pok(a, r) else 'other'}) | deletion-bare {r['it']['bare']!r} "
              f"(right={ok(r['it']['bare'], r)}) | mask-all {r['x']['bare']!r} | known_bare={r['it']['known_bare']}")

print("\n## C. Right drafts broken (dist+inq)")
xs = [r for r in rows if r["cat"] == "right" and r["fam"] in ("dist", "inq")]
print(f"right drafts: {len(xs)}; partner shares the gold answer: {sum(pok(r['draft'], r) for r in xs)}; "
      f"deletion-bare wrong: {sum(not ok(r['it']['bare'], r) for r in xs)}")
for name, f in arms.items():
    br = [r for r in xs if not ok(f(r), r)]
    rev = sum(I.eq(f(r), r["it"]["bare"]) and not ok(r["it"]["bare"], r) for r in br)
    shr = sum(pok(r["draft"], r) for r in br)
    dw = sum(not ok(r["it"]["bare"], r) for r in br)
    print(f"- {name}: broken {len(br)}; deletion-bare also wrong {dw}; edit returns the deletion-bare answer {rev}; "
          f"partner shares gold {shr}")
br = [r for r in xs if not ok(arms["unit-mask"](r), r)]
print("\nunit-mask breaks:")
for r in br:
    print(f"- [{r['fam']}] draft {r['draft']!r} -> {arms['unit-mask'](r)!r} | deletion-bare {r['it']['bare']!r} "
          f"(right={ok(r['it']['bare'], r)}) | mask-all {r['x']['bare']!r} | partner-shares={pok(r['draft'], r)} | {r['it']['user'][:110]!r}")

print("\n## D. Mixed right broken / implied right broken by the unit mask")
for fam, cat in (("mixed", "mixed right"), ("implied", "right")):
    xs = [r for r in rows if r["fam"] == fam and r["cat"] == cat]
    br = [r for r in xs if not ok(arms["unit-mask"](r), r)]
    for r in br:
        pu = [(c["role"], round(c["p"], 2)) for c in r["x"]["ctx"]]
        print(f"- [{fam}] units={pu} draft {r['draft']!r} -> {arms['unit-mask'](r)!r} | known_bare={r['it']['known_bare']} | "
              f"deletion-bare {r['it']['bare']!r}")
