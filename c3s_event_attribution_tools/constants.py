import os

XR_CONCAT_DATA_VARS = 'minimal'

# Relative to the working directory, so a notebook keeps its cache next to itself.
DEFAULT_CACHE_DIRECTORY = os.path.join('.', 'cache')

# Beacon can still add data for recent dates, so a range must end this many days ago before it is cached.
BEACON_CACHE_MIN_AGE_DAYS = 90
