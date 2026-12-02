from . import anomaly, joins, resample, rolling, timezones

ALL_TEMPLATES = {t.id: t for m in (resample, rolling, anomaly, joins, timezones) for t in m.TEMPLATES}
# one per tier, absent from the train split entirely
HELDOUT_TEMPLATES = ("joins.region_median", "anomaly.episode_count", "timezones.mixed_offset_nearest_join")
TRAIN_TEMPLATES = tuple(t for t in ALL_TEMPLATES if t not in HELDOUT_TEMPLATES)
