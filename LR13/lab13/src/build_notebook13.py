"""Собирает lab13_v18.ipynb для Google Colab (ЛР 13, вариант 18). Запуск: python src/build_notebook13.py"""
import json, pathlib, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
rd = lambda n: (ROOT / "src" / n).read_text(encoding="utf-8")
NAMES = ("lab07_lib.py", "lab11_lib.py", "lab13_lib.py")
H = {n: hashlib.sha256((ROOT / "src" / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8] for n in NAMES}
SZ = {n: len((ROOT / "src" / n).read_bytes().replace(b"\r\n", b"\n")) for n in NAMES}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# ЛР 13. Оценка изображений с помощью FID — вариант 18
Набор 3 «диск с шумом» (σ = 0,05) × фактор 6: **число реальных изображений 500 → 2000** при 1000 сгенерированных. Модель base_3000 (базовая GAN из ЛР 11, 3000 шагов, seed обучения 101), подвыборки 101…105.
Гипотезы, допуск и критерии записаны в `reports/journal.md` до запуска. **Среда выполнения — CPU (GPU не включать).** Ориентировочно 40–60 минут (обучение GAN, признаки Inception, расчёты FID).
""")
md("## Ячейка 1. Среда и пакет pytorch-fid (GPU отключается до импорта torch)")
code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["LAB_THREADS"] = str(os.cpu_count())
!pip -q install pytorch-fid
import sys, platform, datetime, torch, numpy, importlib.metadata as im
print("UTC:", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
print("python", sys.version.split()[0], "|", platform.platform())
print("torch", torch.__version__, "| numpy", numpy.__version__, "| pytorch-fid", im.version("pytorch-fid"), "| CPU потоков:", os.cpu_count(), "| CUDA доступна:", torch.cuda.is_available())
assert not torch.cuda.is_available(), "Включена GPU: переключите среду на CPU и перезапустите сеанс"
""")
md("## Ячейка 2. lab07_lib.py, lab11_lib.py, lab13_lib.py (из МУ, без изменений)")
for n in NAMES:
    code(f"%%writefile {n}\n" + rd(n).rstrip("\n"))
md(f"## Ячейка 3. Сверка библиотек (lab07 — {SZ['lab07_lib.py']} байт, {H['lab07_lib.py']}…; lab11 — {SZ['lab11_lib.py']}, {H['lab11_lib.py']}…; lab13 — {SZ['lab13_lib.py']}, {H['lab13_lib.py']}…)")
code(f"""
import hashlib, pathlib
for fn, ref in (("lab07_lib.py", "{H['lab07_lib.py']}"), ("lab11_lib.py", "{H['lab11_lib.py']}"), ("lab13_lib.py", "{H['lab13_lib.py']}")):
    b = pathlib.Path(fn).read_bytes().replace(b"\\r\\n", b"\\n")
    h = hashlib.sha256(b).hexdigest()
    print(fn, len(b), "байт (после нормализации \\\\r\\\\n)", h[:16] + "…", "— совпадает с эталоном" if h.startswith(ref) else "— НЕ СОВПАДАЕТ")
""")
md("## Ячейка 4. Вариант 18: конфигурации A и B; проверка FID на известном ответе (шаг 4 плана)")
code("""
import json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lab07_lib as L7, lab11_lib as G, lab13_lib as L
N = 18
kind, A, B = L.variant_settings(N)
OUT = pathlib.Path("artifacts/v18"); OUT.mkdir(parents=True, exist_ok=True)
print("набор:", kind, "| фактор:", L.FACTORS[(N - 1) % 6])
print("A:", A); print("B:", B)
print("различия A и B:", {kk: (A[kk], B[kk]) for kk in A if A[kk] != B[kk]})
print("подвыборки:", list(L.SEEDS), "| пул:", L.POOL, "| потоков:", torch.get_num_threads())
rng = np.random.default_rng(0)
for n in (500, 2000):
    a_, b_ = rng.standard_normal((n, 2048)), rng.standard_normal((n, 2048))
    t0 = time.perf_counter(); v = L.frechet(a_, b_)
    print(f"E3: frechet(randn, randn), d = 2048, N = {n}: {v:.2f} (не ноль), kid = {L.kid(a_[:1000], b_[:1000]):.4f}, {time.perf_counter() - t0:.1f} с")
""")
md("""
## Ячейка 5. Подготовка (в МУ — `run13.py prep`): только то, что нужно варианту 18
Обучается базовая GAN на 3000 шагов (seed 101) со снимками на шагах 300, 700, 1500, 3000 — как в `L.train_pools`; GAN с сильным дискриминатором и остальные пулы признаков для варианта 18 не нужны и не считаются.
""")
code("""
GEN = L.gen_path(kind)
Xtr, Xte = L7.dataset(kind)[0], L7.dataset(kind)[1]
if not os.path.exists(GEN):
    out = {}
    to_u8 = lambda x: (x.clamp(0, 1) * 255).round().byte().numpy()
    def snap(step, g): out[f"base_{step}"] = to_u8(G.sample(g, L.POOL if step >= 1500 else 1024, 500 + step))
    base = dict(G.BASE); base["steps"] = L.STEPS
    t0 = time.time(); G.train_gan(Xtr, base, 101, snapshots=L.CKPTS, on_snapshot=snap)
    np.savez_compressed(GEN, **out); print("базовая GAN обучена за", round(time.time() - t0), "с; пулы:", {k_: v_.shape for k_, v_ in out.items()})
else:
    print("пулы уже есть:", GEN)
""")
md("""
## Ячейка 6. Признаки Inception: реальные (обучающая, 2048) и base_3000 (2048), изменение размера bilinear
Сначала тест сети на 8 изображениях; признаки каждого пула сохраняются отдельным файлом (возобновляемо). При первом запуске скачиваются веса Inception (≈ 91 МБ).
""")
code("""
gens = np.load(GEN)
tens = lambda a: torch.tensor(a).float() / 255
t0 = time.time(); f8 = L.features(Xtr[:8], "bilinear"); print("тест Inception:", f8.shape, round(time.time() - t0, 1), "с")
jobs = [("real_train_bilinear", lambda: Xtr[:L.POOL]), ("base_3000_bilinear", lambda: tens(gens["base_3000"]))]
feats = {}
for name, get in jobs:
    part = f"part13_{kind}_{name}.npy"
    if not os.path.exists(part):
        t0 = time.time(); np.save(part, L.features(get(), "bilinear").astype(np.float32)); print(name, round(time.time() - t0), "с", flush=True)
    feats[name] = np.load(part)
np.savez(L.feat_path(kind), **feats)
print({k_: v_.shape for k_, v_ in feats.items()})
""")
md("## Ячейка 7. Вариант 18: десять расчётов (5 подвыборок × 2 режима), таблица, признак 2s, допуск")
code("""
def run_variant(seeds):
    AM = {m: [] for m in L.METRICS}; BM = {m: [] for m in L.METRICS}
    for s in seeds:
        ma, mb = L.measure(kind, A, s), L.measure(kind, B, s)
        for m in AM: AM[m].append(ma[m]); BM[m].append(mb[m])
        print("подвыборка", s, "готова: fid A/B = %.2f / %.2f" % (ma["fid"], mb["fid"]), flush=True)
    return AM, BM
t0 = time.time(); AM, BM = run_variant(L.SEEDS); print("расчёт (эквивалент L.variant_summary(18)):", round(time.time() - t0), "с")
ROWS = G.summarize(AM, BM)
TOL = {"fid": 0.01, "fid_inf": 0.01, "kid": 0.02}
TABLE = []
print(f"{'метрика':8s} {'A':>10s} {'s':>8s} {'B':>10s} {'Δ':>9s} {'|Δ|/s':>6s}  2s   допуск (отн. к A)")
for m, a, s, b, d, q, sig in ROWS:
    tol = (f"{'превышен' if abs(d) > TOL[m] * abs(a) else 'не превышен'} ({TOL[m] * 100:.0f} % = {TOL[m] * abs(a):.3f}; Δ = {d / a * 100:+.2f} %)" if m in TOL else "—")
    nd = 3 if m in ("kid", "seconds") else 2
    TABLE.append(dict(metric=m, A=a, s=s, B=b, d=d, ratio=q, sig2s=sig, tol=tol))
    print(f"{m:8s} {a:10.{nd}f} {s:8.{nd}f} {b:10.{nd}f} {d:+9.{nd}f} {q:6.1f}  {'да ' if sig else 'нет'}  {tol}")
fid_row = ROWS[0]
print("\\nкритерий варианта (Δ_fid < 0, |Δ| > 2s, |Δ| > допуска):", "ПОДТВЕРЖДЕНО" if (fid_row[4] < 0 and fid_row[6] and abs(fid_row[4]) > TOL["fid"] * fid_row[1]) else "не подтверждено")
print("\\nпо подвыборкам:", list(L.SEEDS))
for m in L.METRICS:
    df = [b_ - a_ for a_, b_ in zip(AM[m], BM[m])]; nd = 3 if m in ("kid", "seconds") else 2
    print(m); print("  A    ", *[f"{x:9.{nd}f}" for x in AM[m]]); print("  B    ", *[f"{x:9.{nd}f}" for x in BM[m]]); print("  B − A", *[f"{x:+9.{nd}f}" for x in df], f"| Δ<0 на {sum(x < 0 for x in df)} из 5")
""")
md("## Ячейка 8. E2: согласованность — независимый повтор на других подвыборках (201…205)")
code("""
AM2, BM2 = run_variant(range(201, 206))
ROWS2 = G.summarize(AM2, BM2)
for (m, a, s, b, d, q, sig), (_, a1, s1, b1, d1, q1, sig1) in zip(ROWS2, ROWS):
    print(f"{m:8s} повтор: A={a:.3f} s={s:.3f} B={b:.3f} Δ={d:+.3f} |Δ|/s={q:.1f} 2s={'да' if sig else 'нет'} | основной: A={a1:.3f} B={b1:.3f} Δ={d1:+.3f} | разность средних A: {a - a1:+.3f} ({abs(a - a1) / max(s, s1):.1f} s)")
""")
md("## Ячейка 9. Графики: FID и число изображений (N с обеих сторон — шаг 6 плана) и FID при N_gen = 1000 и разном N_real (E4)")
code("""
real = feats["real_train_bilinear"].astype(np.float64); fake = feats["base_3000_bilinear"].astype(np.float64)
def draw(a, n, seed): return a[np.random.default_rng(seed).choice(len(a), n, replace=False)]
NS = (125, 250, 500, 1000, 2000)
fid_n = {n: [L.frechet(draw(real, n, s), draw(fake, n, s)) for s in L.SEEDS] for n in NS}
kid_n = {n: [L.kid(draw(real, min(n, 1000), s), draw(fake, min(n, 1000), s)) for s in L.SEEDS] for n in NS}
fid_nr = {n: [L.frechet(draw(real, n, s), draw(fake, 1000, s)) for s in L.SEEDS] for n in NS}
ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)))
print("N (обе стороны) | fid среднее / s | kid среднее / s")
for n in NS: print(f"{n:5d} | {ms(fid_n[n])[0]:8.2f} / {ms(fid_n[n])[1]:5.2f} | {ms(kid_n[n])[0]:8.3f} / {ms(kid_n[n])[1]:6.3f}")
print("\\nN_real при N_gen = 1000 | fid среднее / s")
for n in NS: print(f"{n:5d} | {ms(fid_nr[n])[0]:8.2f} / {ms(fid_nr[n])[1]:5.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a_, d_, ttl, xl in ((ax[0], fid_n, "FID модели base_3000: N изображений с каждой стороны", "N (с каждой стороны)"), (ax[1], fid_nr, "FID при 1000 сгенерированных: число реальных N_real", "N_real")):
    m_ = [ms(d_[n])[0] for n in NS]; s_ = [ms(d_[n])[1] for n in NS]
    a_.errorbar(NS, m_, yerr=s_, marker="o", capsize=3); a_.set_xscale("log", base=2); a_.set_xticks(NS); a_.set_xticklabels(NS)
    a_.set_title(ttl, fontsize=9); a_.set_xlabel(xl); a_.set_ylabel("FID (среднее ± s по 5 подвыборкам)"); a_.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "fid_vs_n_v18.png", dpi=110); plt.close()
from IPython.display import display
display(Image.open(OUT / "fid_vs_n_v18.png"))
""")
md("## Ячейка 10. E: нулевой уровень — FID между двумя непересекающимися подвыборками реальных сцен (по 1000)")
code("""
RVR = []
for s in L.SEEDS:
    idx = np.random.default_rng(s).permutation(len(real)); RVR.append(L.frechet(real[idx[:1000]], real[idx[1000:2000]]))
print("real vs real, N = 1000 (непересекающиеся):", [round(x, 2) for x in RVR], "| среднее %.2f, s %.2f" % ms(RVR))
print("FID модели при N = 1000 (обе стороны): среднее %.2f; доля нулевого уровня: %.1f %%" % (ms(fid_n[1000])[0], ms(RVR)[0] / ms(fid_n[1000])[0] * 100))
""")
md("## Ячейка 11. Образцы (шаг 8 плана) и E5: шум образцов против шума данных")
code("""
def sheet(x, rows, cols, scale=3):
    g = np.concatenate([np.concatenate(list(x[r * cols:(r + 1) * cols]), axis=1) for r in range(rows)], axis=0)
    return Image.fromarray(g).resize((cols * 32 * scale, rows * 32 * scale), Image.NEAREST)
to_hwc = lambda t: (t.permute(0, 2, 3, 1).numpy() * 255).astype("uint8")
sheet(gens["base_3000"][:32].transpose(0, 2, 3, 1), 4, 8).save(OUT / "sheet32_model_base3000.png")
sheet(to_hwc(Xte[:32]), 4, 8).save(OUT / "sheet32_real_test.png")
ck = np.concatenate([np.concatenate(list(gens[f"base_{c}"][:16].transpose(0, 2, 3, 1)), axis=1) for c in L.CKPTS] + [np.concatenate(list(to_hwc(Xte[:16])), axis=1)], axis=0)
Image.fromarray(ck).resize((16 * 48, 5 * 48), Image.NEAREST).save(OUT / "ckpt_sheet.png")
display(Image.open(OUT / "sheet32_model_base3000.png")); display(Image.open(OUT / "sheet32_real_test.png")); display(Image.open(OUT / "ckpt_sheet.png"))
def bgstats(x):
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
    return dict(bg_hf=bg_hf, ac_h=ac(rr[..., :, :-1], rr[..., :, 1:], m[..., :, :-1], m[..., :, 1:]), ac_v=ac(rr[..., :-1, :], rr[..., 1:, :], m[..., :-1, :], m[..., 1:, :]), bg_frac=float(m.float().mean()), n_ok=int(ok.sum()))
NOISE = dict(real=bgstats(Xte[:1024]), model=bgstats(tens(gens["base_3000"][:1024])))
for k_, v_ in NOISE.items(): print("E5", k_, {a_: round(b_, 4) for a_, b_ in v_.items()})
print("(для белого шума автокорреляция остатка ≈ −0,17)")
""")
md("## Ячейка 12. Итоговый JSON и упаковка артефактов")
code("""
import shutil
from google.colab import files
json.dump(dict(variant=N, kind=kind, A=A, B=B, table=TABLE, A_by_seed=AM, B_by_seed=BM, repeat=dict(A=AM2, B=BM2, rows=[list(r) for r in ROWS2]), fid_vs_n={str(n): v for n, v in fid_n.items()}, kid_vs_n={str(n): v for n, v in kid_n.items()}, fid_vs_nreal={str(n): v for n, v in fid_nr.items()}, real_vs_real=RVR, noise=NOISE,
               versions=dict(torch=torch.__version__, pytorch_fid=im.version("pytorch-fid"))), open(OUT / "summary_v18.json", "w"), ensure_ascii=False, indent=1)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
shutil.make_archive(f"lab13_v18_artifacts_{stamp}", "zip", OUT)
files.download(f"lab13_v18_artifacts_{stamp}.zip")
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebook" / "lab13_v18.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(cells), "ячеек", H, SZ)
