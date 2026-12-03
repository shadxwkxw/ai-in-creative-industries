"""Собирает lab12_v18.ipynb для Google Colab (ЛР 12, вариант 18). Запуск: python src/build_notebook12.py"""
import json, pathlib, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
rd = lambda n: (ROOT / "src" / n).read_text(encoding="utf-8")
H = {n: hashlib.sha256((ROOT / "src" / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8] for n in ("lab07_lib.py", "lab11_lib.py", "lab12_lib.py")}
SZ = {n: len((ROOT / "src" / n).read_bytes().replace(b"\r\n", b"\n")) for n in H}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# ЛР 12. Устойчивость обучения GAN — вариант 18
Режим 3 «минимаксная (насыщающая) потеря генератора при сильном D» (набор «диск с шумом») × приём 6 «dropout 30 % в дискриминаторе». Seed 101…105, 1000 шагов, пакет 64.
Гипотезы, допуск и критерий записаны в `reports/journal.md` до запуска. **Среда выполнения — CPU (GPU не включать).** 12 обучений ≈ 20–40 минут.
""")
md("## Ячейка 1. Среда (GPU отключается до импорта torch)")
code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["LAB_THREADS"] = str(os.cpu_count())
import sys, platform, datetime, torch, numpy
print("UTC:", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
print("python", sys.version.split()[0], "|", platform.platform())
print("torch", torch.__version__, "| numpy", numpy.__version__, "| CPU потоков:", os.cpu_count(), "| CUDA доступна:", torch.cuda.is_available())
assert not torch.cuda.is_available(), "Включена GPU: переключите среду на CPU и перезапустите сеанс"
""")
md("## Ячейка 2. lab07_lib.py, lab11_lib.py, lab12_lib.py (из МУ, без изменений)")
for n in ("lab07_lib.py", "lab11_lib.py", "lab12_lib.py"):
    code(f"%%writefile {n}\n" + rd(n).rstrip("\n"))
md(f"## Ячейка 3. Сверка библиотек (lab07 — {SZ['lab07_lib.py']} байт, {H['lab07_lib.py']}…; lab11 — {SZ['lab11_lib.py']}, {H['lab11_lib.py']}…; lab12 — {SZ['lab12_lib.py']}, {H['lab12_lib.py']}…)")
code(f"""
import hashlib, pathlib
for fn, ref in (("lab07_lib.py", "{H['lab07_lib.py']}"), ("lab11_lib.py", "{H['lab11_lib.py']}"), ("lab12_lib.py", "{H['lab12_lib.py']}")):
    b = pathlib.Path(fn).read_bytes().replace(b"\\r\\n", b"\\n")
    h = hashlib.sha256(b).hexdigest()
    print(fn, len(b), "байт (после нормализации \\\\r\\\\n)", h[:16] + "…", "— совпадает с эталоном" if h.startswith(ref) else "— НЕ СОВПАДАЕТ")
""")
md("## Ячейка 4. Вариант 18: режимы A и B, данные, метрики шума E4–E5")
code("""
import json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lab07_lib as L7, lab11_lib as L11, lab12_lib as L12
N = 18
kind, A, B = L12.variant_settings(N)
c, k = (N - 1) // 6, (N - 1) % 6
OUT = pathlib.Path("artifacts/v18"); OUT.mkdir(parents=True, exist_ok=True)
print("режим:", c + 1, "-", L12.CONTEXTS[c][1], "| приём:", L12.FACTORS[k], "| набор:", kind)
print("A:", A); print("B:", B)
print("различия A и B:", {kk: (A[kk], B[kk]) for kk in A if A[kk] != B[kk]})
print("шагов у A и B:", A["steps"], B["steps"], "| seed:", list(L12.SEEDS), "| устройство:", L11.DEVICE, "| потоков:", torch.get_num_threads())
Xtr_all, Xte = L7.dataset(kind)[0], L7.dataset(kind)[1]
print("обучающих", tuple(Xtr_all.shape), "| тестовых", tuple(Xte.shape))
def bgstats(x):
    \"\"\"E4–E5: остаток яркости x − blur3x3(x) на фоне (нет диска в окне 5x5): среднеквадратичное значение и автокорреляция соседних пикселей.\"\"\"
    g = x.mean(1, keepdim=True)
    r = g - F.avg_pool2d(F.pad(g, (1, 1, 1, 1), mode="reflect"), 3, 1)
    d = x[:, 0:1] - x[:, 2:3]
    disc = (F.avg_pool2d(F.pad(d, (1, 1, 1, 1), mode="reflect"), 3, 1) > 0.15).float()
    mask = F.max_pool2d(disc, 5, 1, 2) == 0
    ok = mask.flatten(1).sum(1) >= 100
    if int(ok.sum()) == 0: return dict(bg_hf=float("nan"), ac_h=float("nan"), ac_v=float("nan"), bg_frac=0.0, n_ok=0)
    m, rr = mask[ok], r[ok]
    bg_hf = float((((rr ** 2) * m).flatten(1).sum(1) / m.flatten(1).sum(1)).sqrt().mean())
    def ac(a, b, ma, mb):
        mm = (ma & mb).float(); return float((a * b * mm).sum() / torch.sqrt(((a * mm) ** 2).sum() * ((b * mm) ** 2).sum()))
    return dict(bg_hf=bg_hf, ac_h=ac(rr[..., :, :-1], rr[..., :, 1:], m[..., :, :-1], m[..., :, 1:]),
                ac_v=ac(rr[..., :-1, :], rr[..., 1:, :], m[..., :-1, :], m[..., 1:, :]), bg_frac=float(m.float().mean()), n_ok=int(ok.sum()))
REAL = bgstats(Xte[:L11.N_EVAL])
print("E4–E5 тестовые сцены:", {kk: round(v, 4) for kk, v in REAL.items()}, "(для белого шума автокорреляция ≈ −0,17)")
def sheet(x, rows, cols, scale=3):
    x = x.permute(0, 2, 3, 1).numpy()
    g = np.concatenate([np.concatenate(list(x[r * cols:(r + 1) * cols]), axis=1) for r in range(rows)], axis=0)
    return Image.fromarray((g * 255).astype("uint8")).resize((cols * 32 * scale, rows * 32 * scale), Image.NEAREST)
sheet(Xte[:32], 4, 8).save(OUT / "data_test32.png")
from IPython.display import display
print("Тестовые сцены набора (32 изображения)"); display(Image.open(OUT / "data_test32.png"))
""")
md("""
## Ячейка 5. Диагностика режима A и «до и после»: A и B, seed 101, снимки на шагах 100, 300, 700, 1000
Метрики и оценки D на каждом снимке, листы 16 образцов, лист 32 образцов на шаге 1000. Оценки D в B считаются с включённым dropout.
""")
code("""
SEED = 101; STEPS = A["steps"]; SNAPS = (100, 300, 700, STEPS)
OBS = {}; GEN = {}
for name, cfg in (("A", A), ("B", B)):
    snaps = {}
    def cb(step, gen, name=name, snaps=snaps):
        snaps[step] = L11.metrics(gen, kind, SEED)
        sheet(L11.sample(gen, 16, 7), 2, 8).save(OUT / f"sheet16_{name}_{step}.png")
        if step == STEPS:
            sheet(L11.sample(gen, 32, 7), 4, 8).save(OUT / f"sheet32_{name}_{step}.png")
    t0 = time.perf_counter()
    gen, hist = L11.train_gan(Xtr_all[:cfg["n_train"]], cfg, SEED, snapshots=SNAPS, on_snapshot=cb)
    OBS[name] = dict(snaps=snaps, hist=hist, seconds=time.perf_counter() - t0); GEN[name] = gen
    print(name, "готово за", round(OBS[name]["seconds"]), "с", flush=True)
print("\\nрежим|шаг|nn_psnr|coverage|diversity|потеря G|потеря D|D на реальных|D на поддельных (потери и D — среднее за 100 шагов перед снимком)")
DYN = []
for name in ("A", "B"):
    h = OBS[name]["hist"]
    for st in SNAPS:
        i1, i0 = st // 10, max(0, st // 10 - 10)
        w = lambda kk: sum(h[kk][i0:i1]) / max(1, len(h[kk][i0:i1])); m = OBS[name]["snaps"][st]
        line = f"{name}|{st}|nn={m['nn_psnr']:.2f}|cv={m['coverage']:.3f}|dv={m['diversity']:.3f}|lg={w('lg'):.3f}|ld={w('ld'):.3f}|dr={w('d_real'):.3f}|df={w('d_fake'):.3f}"
        DYN.append(line); print(line)
open(OUT / "dynamics_v18.txt", "w", encoding="utf-8").write("\\n".join(DYN) + "\\n")
for name in ("A", "B"):
    print(f"E4–E5 образцы {name} (seed 101, шаг {STEPS}):", {kk: round(v, 4) for kk, v in bgstats(L11.sample(GEN[name], L11.N_EVAL, 1000 + SEED)).items()})
""")
md("## Ячейка 6. Листы образцов по шагам и графики оценок D и потерь")
code("""
fig, ax = plt.subplots(4, 2, figsize=(10, 8.4))
for j, name in enumerate(("A", "B")):
    for i, st in enumerate(SNAPS):
        ax[i, j].imshow(Image.open(OUT / f"sheet16_{name}_{st}.png")); ax[i, j].set_title(f"{name}, шаг {st}", fontsize=9); ax[i, j].axis("off")
plt.tight_layout(); plt.savefig(OUT / "samples_by_step_v18.png", dpi=110); plt.close()
def smooth(v, kk=10): v = np.array(v); return np.convolve(v, np.ones(kk) / kk, mode="valid")
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for a_, key, ttl in ((ax[0, 0], "lg", "потеря генератора log(1 − D(G(z)))"), (ax[0, 1], "ld", "потеря дискриминатора"),
                     (ax[1, 0], "d_real", "D на реальных (среднее σ(логита))"), (ax[1, 1], "d_fake", "D на поддельных")):
    for name, col in (("A", "tab:blue"), ("B (dropout 30 %)", "tab:red")):
        v = smooth(OBS[name[0]]["hist"][key]); a_.plot(np.arange(len(v)) * 10 + 50, v, label=f"режим {name}", color=col)
    a_.set_title(ttl, fontsize=9); a_.set_xlabel("шаг"); a_.grid(alpha=.3); a_.legend()
plt.tight_layout(); plt.savefig(OUT / "loss_curves_v18.png", dpi=110); plt.close()
display(Image.open(OUT / "samples_by_step_v18.png")); display(Image.open(OUT / "loss_curves_v18.png"))
display(Image.open(OUT / f"sheet32_A_{STEPS}.png")); display(Image.open(OUT / f"sheet32_B_{STEPS}.png"))
json.dump({kk: dict(snaps={str(s): m for s, m in v["snaps"].items()}, hist=v["hist"], seconds=v["seconds"]) for kk, v in OBS.items()}, open(OUT / "observed_v18.json", "w"))
""")
md("""
## Ячейка 7. Серия: 5 seed × 2 режима = 10 обучений (возобновляемая)
Каждое обучение дописывается в `artifacts/v18/store_v18.jsonl`; при повторном запуске готовые пропускаются.
""")
code("""
STORE = OUT / "store_v18.jsonl"; store = {}
if STORE.exists():
    for line in open(STORE, encoding="utf-8"):
        if line.strip(): r = json.loads(line); store[r["key"]] = r["m"]
key = lambda cfg, seed: json.dumps([kind, sorted(cfg.items()), seed])
def get(cfg, seed):
    kk = key(cfg, seed)
    if kk not in store:
        m, gen, _ = L12.run(kind, cfg, seed)
        m.update(bgstats(L11.sample(gen, L11.N_EVAL, 1000 + seed)))
        store[kk] = m; open(STORE, "a", encoding="utf-8").write(json.dumps(dict(key=kk, m=m)) + "\\n")
        print(f"seed {seed} drop={cfg['drop']}: nn={m['nn_psnr']:.2f} cv={m['coverage']:.3f} dv={m['diversity']:.3f} bg_hf={m['bg_hf']:.4f} ac_h={m['ac_h']:.3f} ac_v={m['ac_v']:.3f} {m['seconds']:.0f} с", flush=True)
    return store[kk]
for s in L12.SEEDS:
    get(A, s); get(B, s)
print("серия готова:", len(store), "обучений")
""")
md("## Ячейка 8. Таблица, признак 2s, допуск, вердикт «помог / не помог / навредил»; значения по seed; E2; E4–E5")
code("""
MK = ("nn_psnr", "coverage", "diversity", "seconds", "bg_hf", "ac_h", "ac_v")
Am = {m: [store[key(A, s)][m] for s in L12.SEEDS] for m in MK}; Bm = {m: [store[key(B, s)][m] for s in L12.SEEDS] for m in MK}
ROWS = L11.summarize(Am, Bm)
TOL = {"nn_psnr": 0.5, "coverage": 0.10, "diversity": 0.05}
def verdict(m, d, sig):
    if m not in ("nn_psnr", "coverage"): return "—"
    big = abs(d) > TOL[m]
    return "помог" if sig and big and d > 0 else "навредил" if sig and big and d < 0 else "эффект не найден при пяти seed"
TABLE = []
print(f"{'метрика':10s} {'A':>9s} {'s':>8s} {'B':>9s} {'Δ':>9s} {'|Δ|/s':>6s}  2s   допуск / вердикт")
for m, a, s, b, d, q, sig in ROWS:
    nd = 4 if m in ("bg_hf", "ac_h", "ac_v") else (2 if m in ("nn_psnr", "seconds") else 3)
    tol = (f"{'превышен' if abs(d) > TOL[m] else 'не превышен'} ({TOL[m]})" if m in TOL else "—")
    TABLE.append(dict(metric=m, A=a, s=s, B=b, d=d, ratio=q, sig2s=sig, tol=tol, verdict=verdict(m, d, sig)))
    print(f"{m:10s} {a:9.{nd}f} {s:8.{nd}f} {b:9.{nd}f} {d:+9.{nd}f} {q:6.1f}  {'да ' if sig else 'нет'}  {tol}; {verdict(m, d, sig)}")
print("\\nпо seed:", list(L12.SEEDS))
for m in ("nn_psnr", "coverage", "diversity", "bg_hf", "ac_h", "ac_v"):
    df = [b - a for a, b in zip(Am[m], Bm[m])]; nd = 4 if m in ("bg_hf", "ac_h", "ac_v") else 3
    print(m); print("  A    ", *[f"{x:8.{nd}f}" for x in Am[m]]); print("  B    ", *[f"{x:8.{nd}f}" for x in Bm[m]]); print("  B − A", *[f"{x:+8.{nd}f}" for x in df], f"| Δ>0 на {sum(x > 0 for x in df)} из 5")
print("\\nE2 воспроизводимость (seed 101: шаг", STEPS, "в обучении под наблюдением − серия):")
for name, cfg in (("A", A), ("B", B)):
    o, sr = OBS[name]["snaps"][STEPS], store[key(cfg, 101)]
    print(" ", name, {m: round(o[m] - sr[m], 5) for m in ("nn_psnr", "coverage", "diversity")})
print("\\nE4–E5: тестовые сцены:", {kk: round(v, 4) for kk, v in REAL.items() if kk in ("bg_hf", "ac_h", "ac_v")})
print("       A (среднее по seed):", {m: round(float(np.mean(Am[m])), 4) for m in ("bg_hf", "ac_h", "ac_v")}, "| B:", {m: round(float(np.mean(Bm[m])), 4) for m in ("bg_hf", "ac_h", "ac_v")})
json.dump(dict(variant=N, kind=kind, A=A, B=B, table=TABLE, A_by_seed=Am, B_by_seed=Bm, real=REAL, torch=torch.__version__), open(OUT / "summary_v18.json", "w"), ensure_ascii=False, indent=1)
""")
md("## Ячейка 9. Упаковка артефактов")
code("""
import shutil
from google.colab import files
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
shutil.make_archive(f"lab12_v18_artifacts_{stamp}", "zip", OUT)
files.download(f"lab12_v18_artifacts_{stamp}.zip")
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebook" / "lab12_v18.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(cells), "ячеек", H, SZ)
