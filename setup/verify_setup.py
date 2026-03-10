# ============================================================
# SATELLITE DISASTER INTELLIGENCE SYSTEM
# verify_setup.py
#
# Run this script to confirm your environment is correctly
# set up before starting development.
#
# Usage:
#   python verify_setup.py
#
# In Google Colab:
#   !python setup/verify_setup.py
# ============================================================

import sys
import importlib
import platform

# ── Console colors ──────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):    print(f"  {GREEN}✔  {msg}{RESET}")
def fail(msg):  print(f"  {RED}✘  {msg}{RESET}")
def warn(msg):  print(f"  {YELLOW}⚠  {msg}{RESET}")
def info(msg):  print(f"  {BLUE}ℹ  {msg}{RESET}")
def header(msg):print(f"\n{BOLD}{BLUE}{'═'*55}{RESET}\n{BOLD}  {msg}{RESET}\n{BOLD}{BLUE}{'═'*55}{RESET}")

# ── Track overall pass/fail ──────────────────────────────────
results = {"passed": 0, "failed": 0, "warned": 0}

def check_import(package_name, import_name=None, min_version=None):
    """Try importing a package and optionally check its version."""
    name = import_name or package_name
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        if min_version and version != "unknown":
            from packaging.version import Version
            if Version(version) < Version(min_version):
                warn(f"{package_name} v{version} (recommended >= {min_version})")
                results["warned"] += 1
                return mod
        ok(f"{package_name:<35} v{version}")
        results["passed"] += 1
        return mod
    except ImportError as e:
        fail(f"{package_name:<35} NOT FOUND — {e}")
        results["failed"] += 1
        return None


# ════════════════════════════════════════════════════════════
# 1. SYSTEM INFO
# ════════════════════════════════════════════════════════════
header("1. SYSTEM INFORMATION")
info(f"Python version  : {sys.version.split()[0]}")
info(f"Platform        : {platform.system()} {platform.release()}")
info(f"Architecture    : {platform.machine()}")

python_version = tuple(int(x) for x in sys.version.split()[0].split(".")[:2])
if python_version >= (3, 10):
    ok(f"Python {sys.version.split()[0]} — compatible")
    results["passed"] += 1
else:
    fail(f"Python {sys.version.split()[0]} — need Python 3.10+")
    results["failed"] += 1


# ════════════════════════════════════════════════════════════
# 2. GPU / PYTORCH CHECK
# ════════════════════════════════════════════════════════════
header("2. PyTorch & GPU")

torch_mod = check_import("torch")
if torch_mod:
    cuda_available = torch_mod.cuda.is_available()
    if cuda_available:
        gpu_name    = torch_mod.cuda.get_device_name(0)
        vram_total  = torch_mod.cuda.get_device_properties(0).total_memory / (1024**3)
        vram_free   = (torch_mod.cuda.get_device_properties(0).total_memory
                       - torch_mod.cuda.memory_allocated(0)) / (1024**3)
        ok(f"CUDA available  — GPU: {gpu_name}")
        ok(f"VRAM Total      : {vram_total:.1f} GB")
        ok(f"VRAM Free       : {vram_free:.1f} GB")
        if vram_total < 3.5:
            warn("VRAM < 4GB — use batch_size=2 and mixed precision always")
        results["passed"] += 2
    else:
        warn("CUDA NOT available — PyTorch will run on CPU only")
        warn("Make sure CUDA 11.8 is installed for GTX 1650")
        results["warned"] += 1

    # Quick tensor test
    try:
        device = "cuda" if cuda_available else "cpu"
        x = torch_mod.randn(4, 6, 256, 256).to(device)
        ok(f"Tensor test passed on {device.upper()} — shape {list(x.shape)}")
        del x
        results["passed"] += 1
    except Exception as e:
        fail(f"Tensor test failed — {e}")
        results["failed"] += 1

check_import("torchvision")


# ════════════════════════════════════════════════════════════
# 3. DEEP LEARNING LIBRARIES
# ════════════════════════════════════════════════════════════
header("3. Deep Learning Libraries")

smp = check_import("segmentation_models_pytorch", "segmentation_models_pytorch")
if smp and torch_mod:
    try:
        model = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            in_channels=6,
            classes=10
        )
        device = "cuda" if torch_mod.cuda.is_available() else "cpu"
        model = model.to(device)

        # Test forward pass with dummy input
        with torch_mod.no_grad():
            dummy = torch_mod.randn(1, 6, 256, 256).to(device)
            out = model(dummy)
        ok(f"U-Net forward pass OK — output shape: {list(out.shape)}")
        del model, dummy, out
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        results["passed"] += 1
    except Exception as e:
        fail(f"U-Net test failed — {e}")
        results["failed"] += 1

check_import("torchinfo")
check_import("torchmetrics")
check_import("albumentations")


# ════════════════════════════════════════════════════════════
# 4. MACHINE LEARNING LIBRARIES
# ════════════════════════════════════════════════════════════
header("4. Machine Learning Libraries")
check_import("sklearn", "sklearn")
check_import("xgboost")
check_import("lightgbm")
check_import("shap")
check_import("joblib")


# ════════════════════════════════════════════════════════════
# 5. GEOSPATIAL LIBRARIES
# ════════════════════════════════════════════════════════════
header("5. Geospatial Libraries")
check_import("rasterio")
check_import("gdal", "osgeo.gdal")
check_import("geopandas")
check_import("pyproj")
check_import("shapely")
check_import("fiona")
check_import("sentinelsat")
check_import("earthpy")
check_import("rasterstats")
check_import("pysheds")
check_import("xarray")
check_import("netCDF4")

# Test rasterio CRS transform
try:
    import rasterio
    from rasterio.crs import CRS
    crs = CRS.from_epsg(4326)
    ok(f"Rasterio CRS test passed — EPSG:4326 loaded")
    results["passed"] += 1
except Exception as e:
    fail(f"Rasterio CRS test failed — {e}")
    results["failed"] += 1

# Test geopandas
try:
    import geopandas as gpd
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    india = world[world["name"] == "India"]
    if len(india) > 0:
        ok(f"GeoPandas test passed — India found in world dataset")
        results["passed"] += 1
    else:
        warn("GeoPandas loaded but India not found in test dataset")
        results["warned"] += 1
except Exception as e:
    fail(f"GeoPandas test failed — {e}")
    results["failed"] += 1


# ════════════════════════════════════════════════════════════
# 6. DATA SCIENCE LIBRARIES
# ════════════════════════════════════════════════════════════
header("6. Data Science Libraries")
check_import("numpy")
check_import("pandas")
check_import("scipy")
check_import("matplotlib")
check_import("seaborn")
check_import("PIL", "PIL")
check_import("cv2")

# Test numpy array operations
try:
    import numpy as np
    arr = np.random.rand(512, 512, 6).astype(np.float32)
    ndvi = (arr[:, :, 3] - arr[:, :, 2]) / (arr[:, :, 3] + arr[:, :, 2] + 1e-8)
    ok(f"NumPy NDVI computation test passed — shape {ndvi.shape}, mean={ndvi.mean():.4f}")
    results["passed"] += 1
except Exception as e:
    fail(f"NumPy test failed — {e}")
    results["failed"] += 1


# ════════════════════════════════════════════════════════════
# 7. ROUTING & NETWORK LIBRARIES
# ════════════════════════════════════════════════════════════
header("7. Routing & Network Libraries")
check_import("osmnx")
check_import("networkx")
check_import("skimage", "skimage")


# ════════════════════════════════════════════════════════════
# 8. VISUALIZATION & DASHBOARD
# ════════════════════════════════════════════════════════════
header("8. Visualization & Dashboard")
check_import("folium")
check_import("streamlit")
check_import("plotly")
check_import("branca")
check_import("fpdf", "fpdf")

# Test folium map creation
try:
    import folium
    m = folium.Map(location=[30.0, 79.0], zoom_start=7)
    html = m._repr_html_()
    ok("Folium map creation test passed — map rendered successfully")
    results["passed"] += 1
except Exception as e:
    fail(f"Folium test failed — {e}")
    results["failed"] += 1


# ════════════════════════════════════════════════════════════
# 9. BACKEND & API LIBRARIES
# ════════════════════════════════════════════════════════════
header("9. Backend & API Libraries")
check_import("fastapi")
check_import("uvicorn")
check_import("pydantic")
check_import("sqlalchemy", "sqlalchemy")
check_import("requests")
check_import("httpx")
check_import("dotenv", "dotenv")
check_import("yaml")
check_import("loguru")
check_import("tqdm")

# Test FastAPI app creation
try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI(title="Test")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    ok("FastAPI health endpoint test passed")
    results["passed"] += 1
except Exception as e:
    fail(f"FastAPI test failed — {e}")
    results["failed"] += 1


# ════════════════════════════════════════════════════════════
# 10. ENVIRONMENT VARIABLES (.env file check)
# ════════════════════════════════════════════════════════════
header("10. Environment Configuration (.env)")

import os
from pathlib import Path

env_path = Path(".env")
env_example_path = Path(".env.example")

if env_path.exists():
    ok(".env file found")
    results["passed"] += 1
    from dotenv import load_dotenv
    load_dotenv()
    owm_key = os.getenv("OPENWEATHERMAP_API_KEY", "")
    if owm_key and owm_key != "your_key_here":
        ok("OPENWEATHERMAP_API_KEY is set")
        results["passed"] += 1

        # Live API test
        try:
            import requests
            url = f"https://api.openweathermap.org/data/2.5/weather?lat=30.09&lon=78.27&appid={owm_key}"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                ok(f"OpenWeatherMap API live test passed — City: {data.get('name', 'Unknown')}")
                results["passed"] += 1
            elif resp.status_code == 401:
                warn("OpenWeatherMap API key is invalid or not activated yet (wait 10 mins after signup)")
                results["warned"] += 1
            else:
                warn(f"OpenWeatherMap API returned status {resp.status_code}")
                results["warned"] += 1
        except Exception as e:
            warn(f"OpenWeatherMap API test skipped — no internet or timeout: {e}")
            results["warned"] += 1
    else:
        warn("OPENWEATHERMAP_API_KEY not set in .env — needed for weather module")
        warn("Get free key at: https://openweathermap.org/api")
        results["warned"] += 1
else:
    warn(".env file not found — create one from .env.example")
    warn("Copy .env.example to .env and fill in your API keys")
    results["warned"] += 1

if not env_example_path.exists():
    # Create .env.example for the user
    env_example_content = """# ============================================================
# SATELLITE DISASTER INTELLIGENCE SYSTEM
# .env.example — Copy this to .env and fill in your values
# NEVER commit .env to GitHub
# ============================================================

# OpenWeatherMap API (free at openweathermap.org)
OPENWEATHERMAP_API_KEY=your_key_here

# Copernicus Sentinel Hub (free at scihub.copernicus.eu)
SENTINEL_USERNAME=your_username_here
SENTINEL_PASSWORD=your_password_here

# NASA Earthdata (free at earthdata.nasa.gov)
NASA_EARTHDATA_USERNAME=your_username_here
NASA_EARTHDATA_PASSWORD=your_password_here

# Project paths
DATA_DIR=./data
PROCESSED_DIR=./data/processed
MODELS_DIR=./data/models
OUTPUTS_DIR=./outputs

# API settings
API_KEY=change_this_to_a_random_secret_key
API_HOST=0.0.0.0
API_PORT=8000

# Dashboard settings
DASHBOARD_PORT=8501

# Region of interest (default: Uttarakhand, India)
DEFAULT_REGION=uttarakhand
DEFAULT_BBOX_MINLON=78.0
DEFAULT_BBOX_MINLAT=29.5
DEFAULT_BBOX_MAXLON=80.5
DEFAULT_BBOX_MAXLAT=31.5
"""
    with open(".env.example", "w") as f:
        f.write(env_example_content)
    ok(".env.example created — copy it to .env and fill in your API keys")


# ════════════════════════════════════════════════════════════
# 11. PROJECT FOLDER STRUCTURE CHECK
# ════════════════════════════════════════════════════════════
header("11. Project Folder Structure")

required_dirs = [
    "data/raw",
    "data/processed",
    "data/models",
    "modules/terrain",
    "modules/flood",
    "modules/landslide",
    "modules/weather",
    "modules/risk_fusion",
    "modules/routing",
    "api",
    "dashboard",
    "tests",
    "notebooks",
    "outputs",
    "setup",
]

for d in required_dirs:
    path = Path(d)
    if path.exists():
        ok(f"/{d}")
        results["passed"] += 1
    else:
        path.mkdir(parents=True, exist_ok=True)
        ok(f"/{d}  ← created automatically")
        results["passed"] += 1

# Create __init__.py files for Python packages
module_dirs = [
    "modules", "modules/terrain", "modules/flood",
    "modules/landslide", "modules/weather",
    "modules/risk_fusion", "modules/routing",
    "api", "dashboard", "tests"
]
for d in module_dirs:
    init = Path(d) / "__init__.py"
    if not init.exists():
        init.touch()

ok("__init__.py files created in all module directories")
results["passed"] += 1


# ════════════════════════════════════════════════════════════
# FINAL REPORT
# ════════════════════════════════════════════════════════════
total = results["passed"] + results["failed"] + results["warned"]

print(f"\n{BOLD}{'═'*55}")
print(f"  VERIFICATION COMPLETE")
print(f"{'═'*55}{RESET}")
print(f"  {GREEN}Passed : {results['passed']}{RESET}")
print(f"  {YELLOW}Warnings: {results['warned']}{RESET}")
print(f"  {RED}Failed : {results['failed']}{RESET}")
print(f"{BOLD}{'═'*55}{RESET}\n")

if results["failed"] == 0 and results["warned"] == 0:
    print(f"{GREEN}{BOLD}  ✔ ALL CHECKS PASSED — Environment is ready!{RESET}")
    print(f"  You can now start with Prompt 2 (Sentinel-2 download).\n")
elif results["failed"] == 0:
    print(f"{YELLOW}{BOLD}  ⚠ READY WITH WARNINGS — Fix warnings before proceeding.{RESET}")
    print(f"  Most warnings are about missing API keys — get them now.\n")
else:
    print(f"{RED}{BOLD}  ✘ SOME CHECKS FAILED — Fix errors before proceeding.{RESET}")
    print(f"\n  Common fixes:")
    print(f"  • GDAL/rasterio error  → conda install -c conda-forge gdal rasterio")
    print(f"  • PyTorch CUDA error   → pip install torch --index-url https://download.pytorch.org/whl/cu118")
    print(f"  • Any other package    → pip install <package-name>")
    print(f"  • After fixing, run    → python setup/verify_setup.py again\n")

print(f"  {BLUE}Next step: Set up your .env file with API keys{RESET}")
print(f"  {BLUE}Then run Prompt 2 to download your first Sentinel-2 tile{RESET}\n")