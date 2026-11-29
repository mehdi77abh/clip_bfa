#!/usr/bin/env bash
# check_caltech_dataset.sh
# Read-only Caltech-101 dataset/environment fingerprint for comparing machines.
#
# Run from anywhere:
#   bash /path/to/clip_bfa/check_caltech_dataset.sh
# or with a specific attack environment:
#   PY=/path/to/vlm_attack/bin/python bash check_caltech_dataset.sh
#
# Optional:
#   HASH_CONTENT=0   skip the per-image MD5 pass (fast, paths+sizes only)
#   OUT_DIR=/tmp/x   write reports/manifests there
#
# It writes:
#   caltech_check_<host>.txt
#   caltech_manifest_<host>.tsv        (relative path, size)
#   caltech_md5_<host>.tsv             (relative path, md5) if HASH_CONTENT=1
#   caltech_class_counts_<host>.tsv
#
# Compare the *_SHA256= lines between machines.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${1:-$SCRIPT_DIR}"
DATA="$REPO/data"
PKG="$REPO/proposed_method/modular_new_pipeline"

HOST="$(hostname 2>/dev/null | tr -cd 'A-Za-z0-9._-')"
[ -n "$HOST" ] || HOST="unknown"
OUT_DIR="${OUT_DIR:-$REPO/caltech_check_out}"
HASH_CONTENT="${HASH_CONTENT:-1}"
mkdir -p "$OUT_DIR"

REPORT="$OUT_DIR/caltech_check_${HOST}.txt"

PY="${PY:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then
    PY="python3"
fi
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: no python/python3 on PATH; set PY=/path/to/python" >&2
    exit 1
fi

echo "repo     : $REPO"
echo "python   : $PY"
echo "report   : $REPORT"
echo "content  : HASH_CONTENT=$HASH_CONTENT"
echo

"$PY" - "$REPO" "$OUT_DIR" "$HOST" "$HASH_CONTENT" <<'PY' | tee "$REPORT"
import ast
import hashlib
import json
import os
import platform
import socket
import sys

repo, out_dir, host, hash_content = sys.argv[1:5]
hash_content = str(hash_content).lower() not in ("0", "false", "no", "off")

data = os.path.join(repo, "data")
pkg = os.path.join(repo, "proposed_method", "modular_new_pipeline")
loader = os.path.join(data, "caltech101", "101_ObjectCategories")
flat_alt = os.path.join(data, "caltech-101", "101_ObjectCategories")
nested_alt = os.path.join(data, "caltech-101", "caltech-101",
                          "101_ObjectCategories")
class_txt = os.path.join(pkg, "class_texts", "caltech101", "classes.txt")
config_json = os.path.join(pkg, "config.json")
data_py = os.path.join(pkg, "data.py")
make_py = os.path.join(pkg, "make_class_texts.py")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_files(path):
    if not os.path.isdir(path):
        return []
    return [f for f in os.listdir(path)
            if os.path.isfile(os.path.join(path, f))
            and f.lower().endswith(IMG_EXTS)]


def walk_rows(root):
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for f in sorted(filenames):
            p = os.path.join(dirpath, f)
            rel = os.path.relpath(p, root)
            rows.append((rel, os.path.getsize(p), p))
    rows.sort()
    return rows


def print_header():
    print("=" * 78)
    print("CALTECH-101 DATASET / ENVIRONMENT FINGERPRINT")
    print("=" * 78)
    print(f"host        : {socket.gethostname()}")
    print(f"platform    : {platform.platform()}")
    print(f"python      : {sys.version.split()[0]}")
    print(f"repo        : {repo}")
    print(f"data root   : {data}")
    print(f"loader dir  : {loader}")
    print(f"python bin  : {sys.executable}")


def show_copy(label, path):
    print(f"\n[{label}] {path}")
    if not os.path.isdir(path):
        print("  NOT FOUND")
        return None
    dirs = sorted(d for d in os.listdir(path)
                  if os.path.isdir(os.path.join(path, d)))
    print(f"  category dirs: {len(dirs)}")
    bg = [d for d in dirs if d.lower().startswith("background")]
    if not bg:
        print("  BACKGROUND-like dir: NONE")
    for d in bg:
        p = os.path.join(path, d)
        entries = sorted(os.listdir(p))
        files = [f for f in entries if os.path.isfile(os.path.join(p, f))]
        imgs = image_files(p)
        non_img = sorted(set(files) - set(imgs))
        print(f"  {d}: entries={len(entries)} files={len(files)} "
              f"image_files={len(imgs)} non_image={non_img}")
    empty = [d for d in dirs if not image_files(os.path.join(path, d))]
    print(f"  empty/non-image category dirs: {empty if empty else 'NONE'}")
    return dirs


print_header()

# ── 1. File layout ────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("1. FILE LAYOUT")
print("=" * 78)
loader_dirs = show_copy("CANONICAL loader copy", loader)
show_copy("flat alternative (make_class_texts path)",
          flat_alt)
show_copy("nested alternative", nested_alt)
print(f"\nmake_class_texts.py's Caltech path exists: "
      f"{os.path.isdir(flat_alt)}")

if loader_dirs is None:
    print("\nERROR: canonical loader copy missing; cannot fingerprint it.")
    sys.exit(2)

# ── 2. Manifests ──────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("2. MANIFESTS")
print("=" * 78)
rows = walk_rows(loader)
manifest_path = os.path.join(out_dir, f"caltech_manifest_{host}.tsv")
with open(manifest_path, "w") as f:
    for rel, size, _ in rows:
        f.write(f"{rel}\t{size}\n")
manifest_sha = sha256_file(manifest_path)
print(f"files: {len(rows)}")
print(f"manifest: {manifest_path}")
print(f"MANIFEST_SHA256={manifest_sha}")

if hash_content:
    md5_path = os.path.join(out_dir, f"caltech_md5_{host}.tsv")
    with open(md5_path, "w") as f:
        for i, (rel, size, p) in enumerate(rows, 1):
            f.write(f"{rel}\t{md5_file(p)}\n")
            if i % 2000 == 0:
                print(f"  hashed {i}/{len(rows)} images...", flush=True)
    content_sha = sha256_file(md5_path)
    print(f"md5 manifest: {md5_path}")
    print(f"CONTENT_MD5_SHA256={content_sha}")
else:
    print("CONTENT_MD5_SHA256=SKIPPED")

# ── 3. Per-class counts ───────────────────────────────────────────────
print("\n" + "=" * 78)
print("3. PER-CLASS COUNTS")
print("=" * 78)
count_rows = []
for d in sorted(loader_dirs):
    p = os.path.join(loader, d)
    entries = sorted(os.listdir(p))
    files = [f for f in entries if os.path.isfile(os.path.join(p, f))]
    imgs = image_files(p)
    non_img = sorted(set(files) - set(imgs))
    count_rows.append((d, len(entries), len(files), len(imgs),
                       ",".join(non_img)))
count_path = os.path.join(out_dir, f"caltech_class_counts_{host}.tsv")
with open(count_path, "w") as f:
    f.write("category\tentries\tfiles\timage_files\tnon_image_files\n")
    for row in count_rows:
        f.write("\t".join(str(x) for x in row) + "\n")
counts_sha = sha256_file(count_path)
print(f"counts: {count_path}")
print(f"CLASS_COUNTS_SHA256={counts_sha}")
print("smallest classes:")
for row in sorted(count_rows, key=lambda r: r[3])[:8]:
    print(f"  {row[0]:24s} image_files={row[3]}")

# ── 4. classes.txt ────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("4. CLASS TEXT FILE")
print("=" * 78)
names = []
if os.path.isfile(class_txt):
    names = [ln.strip() for ln in open(class_txt, errors="replace")
             if ln.strip()]
    print(f"path: {class_txt}")
    print(f"lines: {len(names)}")
    print(f"first4: {names[:4]}")
    print(f"index3: {names[3] if len(names) > 3 else '<missing>'}")
    bg = [i for i, n in enumerate(names) if "background" in n.lower()]
    print(f"background lines: {bg if bg else 'NONE'}")
    print(f"CLASSES_SHA256={sha256_file(class_txt)}")
else:
    print(f"NOT FOUND: {class_txt}")

# ── 5. Rename/alignment check ─────────────────────────────────────────
print("\n" + "=" * 78)
print("5. CLASS-NAME ALIGNMENT")
print("=" * 78)
renames = {}
if os.path.isfile(data_py):
    tree = ast.parse(open(data_py, errors="replace").read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and \
                        target.id == "CALTECH101_RENAMES":
                    renames = ast.literal_eval(node.value)
    print(f"CALTECH101_RENAMES keys: {len(renames)}")
else:
    print(f"NOT FOUND: {data_py}")

generated = []
for d in sorted(loader_dirs):
    if d == "BACKGROUND_Google":
        continue
    generated.append(renames.get(d, d.replace("_", " ").lower()))
print(f"generated from loader dirs: {len(generated)}")
print(f"classes.txt lines: {len(names)}")
print(f"exact match: {generated == names}")
if generated != names:
    for i, (a, b) in enumerate(zip(generated, names)):
        if a != b:
            print(f"first mismatch at {i}: disk={a!r} txt={b!r}")
            break

# ── 6. config.json ────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("6. CONFIG")
print("=" * 78)
try:
    cfg = json.load(open(config_json))
    ent = cfg.get("datasets", {}).get("Caltech101", {})
    print(f"Caltech101 loader: {ent.get('loader')}")
    print(f"Caltech101 root: {ent.get('root')}")
    print(f"Caltech101 class_text_dir: {ent.get('class_text_dir')}")
    print(f"Caltech101 n_classes: {ent.get('n_classes')}")
except Exception as e:
    print(f"could not read config: {type(e).__name__}: {e}")

# ── 7. Torchvision view ───────────────────────────────────────────────
print("\n" + "=" * 78)
print("7. TORCHVISION VIEW")
print("=" * 78)
try:
    import torch
    import torchvision
    from torchvision import datasets
    print(f"torch: {torch.__version__}  torchvision: {torchvision.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device 0: {torch.cuda.get_device_name(0)}")
    ds = datasets.Caltech101(root=data, download=False,
                             target_type="category")
    print(f"len(ds): {len(ds)}")
    print(f"len(ds.categories): {len(ds.categories)}")
    print(f"BACKGROUND_Google in categories: "
          f"{'BACKGROUND_Google' in ds.categories}")
    print(f"category 3: "
          f"{ds.categories[3] if len(ds.categories) > 3 else '<missing>'}")
    print(f"first 6: {ds.categories[:6]}")
    print(f"last 6: {ds.categories[-6:]}")
    print(f"len(ds.y): {len(ds.y)}")
except Exception as e:
    print(f"torchvision check failed: {type(e).__name__}: {e}")
    print("(filesystem fingerprints above are still valid)")

# ── 8. Optional packages ──────────────────────────────────────────────
print("\n" + "=" * 78)
print("8. OPTIONAL PACKAGES")
print("=" * 78)
for mod in ("clip", "transformers", "numpy", "PIL"):
    try:
        m = __import__(mod)
        print(f"{mod:12s} {getattr(m, '__version__', '?')}  "
              f"{getattr(m, '__file__', '?')}")
    except Exception as e:
        print(f"{mod:12s} not importable ({type(e).__name__})")

# ── 9. Summary ────────────────────────────────────────────────────────
print("\n" + "=" * 78)
print("9. SUMMARY HASHES (compare these lines between machines)")
print("=" * 78)
print(f"MANIFEST_SHA256={manifest_sha}")
if hash_content:
    print(f"CONTENT_MD5_SHA256={content_sha}")
else:
    print("CONTENT_MD5_SHA256=SKIPPED")
print(f"CLASS_COUNTS_SHA256={counts_sha}")
if os.path.isfile(class_txt):
    print(f"CLASSES_SHA256={sha256_file(class_txt)}")
print(f"FILES={len(rows)}")
print(f"CATEGORY_DIRS={len(loader_dirs)}")
print(f"CLASSES_TXT_LINES={len(names)}")
PY
STATUS=${PIPESTATUS[0]}

echo
echo "report saved: $REPORT"
echo "manifests in: $OUT_DIR"
if [ "$STATUS" -ne 0 ]; then
    echo "WARNING: python exited with status $STATUS" >&2
fi
exit "$STATUS"
