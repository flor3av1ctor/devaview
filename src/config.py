# src/config.py - project-wide settings

AOI_PATH = "data/aoi.geojson"
DEMO_TILE_PATH = "data/demo_tile.geojson"
STUDY_TILE_PATH = "data/study_tile.geojson"   # 10 x 10 km, chosen by scan_aoi.py (most forest loss)

FIRST_YEAR = 2017
LAST_YEAR = 2026
SEASON_START = "06-01"
SEASON_END = "09-15"

S2_CATALOG = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-l2a"
CLOUD_MAX = 20          # tile-level %, chosen from data_counts_s2.csv (>= 11 dates every summer)


MIN_DATES = 10
S1_CATALOG = "https://planetarycomputer.microsoft.com/api/stac/v1"
S1_COLLECTION = "sentinel-1-rtc"
S1_ORBIT = ("ascending", "102") #chose verified in search_s1

CRS = "EPSG:32634"      # UTM zone 34N
RESOLUTION = 10   
DROP = -0.3       # NBR drop between two summers that counts as a strong drop

TRAINING_PATH = "data/training.gpkg"
OUT_PATH = "outputs/features.csv"
MAX_PX = 40            # max pixels sampled per polygon per year -> every polygon counts about equally
BLOCK_PX = 100         # 100 px = 1 km blocks for spatial cross-validation
SEED = 42

