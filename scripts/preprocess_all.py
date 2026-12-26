import glob
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import holidays
import numpy as np
import polars as pl

from afrr_shap.config import (
    DEFAULT_CONFIG,
    DEV_START,
    TEST_END,
    TEST_START,
    TIME_FEATURES,
)
from afrr_shap.data_series import missing_series
from afrr_shap.paths import (
    APG_DIR,
    BALTIC_DIR,
    BORZEN_DIR,
    ELIA_DIR,
    EMS_DIR,
    ENTSOE_DIR,
    FX_RATES_PATH,
    NETZTRANSPARENZ_DIR,
    OFFICIAL_PRICES_DIR,
    OKTE_DIR,
    PROCESSED_DIR,
    SWISSGRID_DIR,
    WEATHER_DIR,
)

# Mapping from Country Code to ERA5 Country Name
CC_TO_NAME = {
    "AT": "austria",
    "BE": "belgium",
    "BA": "bosnia_and_herz",
    "HR": "croatia",
    "FI": "finland",
    "GR": "greece",
    "HU": "hungary",
    "LV": "latvia",
    "LT": "lithuania",
    "PL": "poland",
    "PT": "portugal",
    "RO": "romania",
    "RS": "serbia",
    "SK": "slovakia",
    "ES": "spain",
    "CH": "switzerland",
    "UA": "ukraine",
    "DE": "germany",
    "FR": "france",
    "CZ": "czechia",
    "SI": "slovenia",
    "EE": "estonia",
    "NL": "netherlands",
}

# Countries where imbalance settlement / aFRR is natively hourly (or 30-min in FR) for most of the data
# EE: hourly until 2024, then hourly values repeated in every quarter-hour until 31 March 2025 (BALTIC_HOURLY_UNTIL)
HOURLY_COUNTRIES = {"BA", "LT", "LV", "PT", "RS", "FR", "EE"}

# Countries left out of the study, with the reason (checked against the TSO's and regulator's own data)
EXCLUDED_COUNTRIES = {
    "BA": "the ENTSO-E imbalance volume is not the system imbalance (2019-21 unsigned and mostly zero, "
    "2022-25 18-63x the regulator's annual BRP imbalance totals, uncorrelated with NOSBiH's published "
    "deviation); prices are administered and in BAM; no ENTSO-E data after 8 Dec 2025, so no test year",
}

# First year used for the countries whose data were hourly before: they become quarter-hourly in the course of this year
# (HR: on 1 January). The price in ES (until 30 Nov 2024) and FI (until 18 Mar 2025) was still set per hour, so its four
# quarter-hours are equal (PIPELINE.md §9.4)
CUTOFF_YEARS = {
    "ES": 2022,
    "RO": 2021,
    "FI": 2023,
    "HR": 2024,
    "PL": 2024,
    "SI": 2021,
    "CZ": 2024,
}

# Countries whose market changed so much that older data describes a different system
TRAIN_START = {
    # PSE balancing market reform: 15-min settlement and new imbalance pricing from 14 June 2024 (local midnight)
    "PL": datetime(2024, 6, 13, 22, tzinfo=UTC),
    # EMS's settlement data (EMS_SOURCES) begin on 1 January 2021, but wind generation and the day-ahead wind and solar
    # forecasts only on 22 March 2022 (local midnight). Starting there keeps them; the MAE of 2025 changes by less than 1 %
    "RS": datetime(2022, 3, 21, 23, tzinfo=UTC),
    # CZ (OTE) settles every 15 min with a single imbalance price from 1 July 2024 (local midnight). Before, ENTSO-E
    # "Long" held the imbalance price in the system's direction and "Short" the counter-imbalance price, hourly
    "CZ": datetime(2024, 6, 30, 22, tzinfo=UTC),
    # Features broken at the start of the data (see FAKE_VALUES): the AT day-ahead solar forecast is 2 x the actual
    # until Feb 2020, CH and EE solar cover only part of the fleet until 2019 / Jan 2020. Starting later keeps these
    # features for the remaining years instead of dropping them for being more than 10% missing in training.
    "AT": datetime(2020, 2, 29, 23, tzinfo=UTC),
    "CH": datetime(2019, 12, 31, 23, tzinfo=UTC),
    "EE": datetime(2020, 1, 31, 22, tzinfo=UTC),
}
# Local clock per country for calendar features
LOCAL_TZ = {
    "AT": "Europe/Vienna",
    "BA": "Europe/Sarajevo",
    "BE": "Europe/Brussels",
    "CH": "Europe/Zurich",
    "DE": "Europe/Berlin",
    "ES": "Europe/Madrid",
    "FI": "Europe/Helsinki",
    "FR": "Europe/Paris",
    "GR": "Europe/Athens",
    "HR": "Europe/Zagreb",
    "HU": "Europe/Budapest",
    "LT": "Europe/Vilnius",
    "LV": "Europe/Riga",
    "PL": "Europe/Warsaw",
    "PT": "Europe/Lisbon",
    "RO": "Europe/Bucharest",
    "RS": "Europe/Belgrade",
    "SK": "Europe/Bratislava",
    "CZ": "Europe/Prague",
    "SI": "Europe/Ljubljana",
    "EE": "Europe/Tallinn",
    "NL": "Europe/Amsterdam",
}
# generation_import repeats the generation and import categories column for column
SKIP_CATEGORIES = {"generation_import"}
# Harmonised technical price limit of the European balancing platforms (PICASSO/MARI);
# balancing-energy prices beyond it are publication errors (e.g. SK aFRR Up -529,189 EUR/MWh on 2025-09-21)
BALANCING_PRICE_LIMIT = 15_000
# Target series: raw ENTSO-E column -> name used everywhere downstream (features, targets, results, figures).
# ENTSO-E "Long" is the price for a balance responsible party that is long (surplus), "Short" the price for
# one that is short (deficit). Under dual pricing short >= long; under single pricing they are equal.
TARGET_RENAME = {
    "imbalance_prices - Long": "imbalance_price_long",
    "imbalance_prices - Short": "imbalance_price_short",
    "imbalance_volumes - value": "imbalance_volume",
}
LONG_PRICE, SHORT_PRICE, VOLUME = TARGET_RENAME.values()
# Periods in which the TSO published Long and Short the wrong way round. HU until 1 May 2021 (local midnight):
# 'Long' is above 'Short' in every quarter-hour of 2019-2020, which dual pricing rules out; from that day HU is
# single-priced and the two are equal. The two columns are swapped back before this instant (UTC).
SWAPPED_LONG_SHORT = {"HU": datetime(2021, 4, 30, 22, tzinfo=UTC)}
# Periods judged to be publication errors; every value of the category is blanked, so these rows drop out.
BAD_DATA = {
    # HU volumes in Jan-Mar 2019 are all positive (absolute values without a sign); signed from 1 April 2019
    ("HU", "imbalance_volumes"): [
        (
            datetime(2018, 12, 31, 23, tzinfo=UTC),
            datetime(2019, 3, 31, 22, tzinfo=UTC),
        ),
    ],
    # CZ publishes 0 for volume and both prices from local noon of 4 July 2025 to midnight (the API serves the same),
    # between quarter-hours priced at 3,000-12,000 EUR/MWh
    ("CZ", "imbalance_volumes"): [
        (
            datetime(2025, 7, 4, 10, tzinfo=UTC),
            datetime(2025, 7, 4, 22, tzinfo=UTC),
        ),
    ],
    ("CZ", "imbalance_prices"): [
        (
            datetime(2025, 7, 4, 10, tzinfo=UTC),
            datetime(2025, 7, 4, 22, tzinfo=UTC),
        ),
    ],
    # DE volumes on ENTSO-E are another quantity until the price formula changed on 22 June 2022 (r 0.4-0.75 with the
    # quality-assured balance, 0.99 from July 2022), so they cannot fill the operators' gap of March to May 2022
    ("DE", "imbalance_volumes"): [
        (
            datetime(2018, 12, 31, 23, tzinfo=UTC),
            datetime(2022, 6, 21, 22, tzinfo=UTC),
        ),
    ],
    # NL prices until 16 February 2020, and again from 21 May to 11 July 2020 (local days), are the prices of upward (in
    # "Long") and downward activation (in "Short"), with 0 where nothing was activated, and not the settlement prices. In
    # two-price periods Long is then above Short, which the Dutch rules exclude; outside these windows it is in 16 periods
    ("NL", "imbalance_prices"): [
        (
            datetime(2018, 12, 31, 23, tzinfo=UTC),
            datetime(2020, 2, 16, 23, tzinfo=UTC),
        ),
        (
            datetime(2020, 5, 20, 22, tzinfo=UTC),
            datetime(2020, 7, 11, 22, tzinfo=UTC),
        ),
    ],
    # NL generation: 11 single quarter-hours of "Other" about 17 GW above both neighbours (18-28 GW; the load is 10-13
    # GW), one each of the solar and waste plants' own consumption (200 and 3,658 MW between zeros), and the repeated
    # hour of the autumn clock change in the three years in which part of the plants is missing from it. The forward
    # fill puts the value of the quarter-hour before in their place
    ("NL", "generation"): [
        *(
            (t, t + timedelta(minutes=15))
            for t in (
                datetime(2022, 8, 10, 14, 45, tzinfo=UTC),
                datetime(2023, 2, 14, 12, 15, tzinfo=UTC),
                datetime(2023, 4, 8, 17, 0, tzinfo=UTC),
                datetime(2023, 4, 11, 9, 0, tzinfo=UTC),
                datetime(2023, 4, 14, 1, 0, tzinfo=UTC),
                datetime(2023, 4, 24, 17, 0, tzinfo=UTC),
                datetime(2023, 4, 27, 9, 0, tzinfo=UTC),
                datetime(2023, 4, 30, 1, 0, tzinfo=UTC),
                datetime(2023, 5, 10, 17, 0, tzinfo=UTC),
                datetime(2023, 5, 13, 9, 0, tzinfo=UTC),
                datetime(2023, 8, 24, 21, 45, tzinfo=UTC),
                datetime(2023, 8, 25, 21, 45, tzinfo=UTC),
                datetime(2023, 8, 27, 8, 15, tzinfo=UTC),
            )
        ),
        *(
            (t, t + timedelta(hours=1))
            for t in (
                datetime(2020, 10, 25, tzinfo=UTC),
                datetime(2024, 10, 27, tzinfo=UTC),
                datetime(2026, 10, 25, tzinfo=UTC),
            )
        ),
    ],
    # NL load: single quarter-hours 1.8-4.1 GW away from both neighbours
    ("NL", "load"): [
        (t, t + timedelta(minutes=15))
        for t in (
            datetime(2020, 6, 23, 0, 45, tzinfo=UTC),
            datetime(2024, 10, 7, 14, 30, tzinfo=UTC),
            datetime(2025, 1, 8, 16, 0, tzinfo=UTC),
            datetime(2026, 8, 12, 18, 15, tzinfo=UTC),
        )
    ],
    # SI volumes on ENTSO-E are another quantity since the accession to PICASSO on 1 July 2026 (scripts/borzen_import.py),
    # so they cannot fill the weeks for which Borzen has no value yet
    ("SI", "imbalance_volumes"): [
        (
            datetime(2026, 6, 30, 22, tzinfo=UTC),
            datetime(2100, 1, 1, tzinfo=UTC),
        ),
    ],
}

# Countries whose volume on ENTSO-E is not the system imbalance and for which no other source was found. It is not used,
# neither as a target nor as an input. Checked on 2026-12-24:
# - ES: in 2019 its monthly sums equal REE's net balancing energy (r 1.00, with the sign of the activation); from January
#   2020 it is about a tenth as large (3-16 % of the balancing energy activated in a year, no stable correlation with its
#   balance), and its sign fits the side of the day-ahead price on which the imbalance price lies in only 55 % of the
#   hours, against 65-92 % in the other countries (experiments/data_check/targets_vs_operators.py). REE's quarter-hourly
#   values need a personal e-sios key.
# - NL: the series (published for 2019 and from 23 May 2023) is the control error that remains after balancing (FRCE). Its mean,
#   standard deviation and percentiles equal those of the Dutch LFC block in ENTSO-E's LFC annual report 2025 in the
#   months of 2024 and 2025, mostly to 1 MW (experiments/data_check/volume_vs_control_error.py; in the other countries the
#   volume is 1.7-33 times as large). TenneT's own balancing data need a personal API key.
UNUSABLE_VOLUME = {"ES", "NL"}

# Volumes published as MW (average power over the quarter-hour) instead of MWh per quarter-hour; divided by 4.
# FI: ENTSO-E FI = 4 x eSett's imbalance (MWh) in every month checked 2023-2026 (median ratio 3.83-4.02).
VOLUME_MW_TO_MWH = {"FI": datetime(2023, 1, 1, tzinfo=UTC)}

# Imbalance volume sign convention, for every country: positive = system long (surplus), negative = short
# (deficit), as the EB GL 'imbalance' (Art. 2(8)) and as published by most TSOs. Periods in which the
# published volume has the opposite sign are multiplied by -1. Bounds are local dates [start, end); None = open.
VOLUME_SIGN_FLIP = {
    # Checked against APG's own control-area imbalance (DRZ, positive = surplus; transparency.apg.at API
    # from 2023, Deltaregelzone archive before): ENTSO-E AT = -APG/4 in every month except May 2020,
    # Nov 2022, Jan 2023, Jul 2024 and from Dec 2024, where it is +APG/4.
    "AT": [
        (None, (2020, 5, 1)),
        ((2020, 6, 1), (2022, 11, 1)),
        ((2022, 12, 1), (2023, 1, 1)),
        ((2023, 2, 1), (2024, 7, 1)),
        ((2024, 8, 1), (2024, 12, 1)),
    ],
    # MAVIR publishes 'KE' (imbalance energy), whose sign is opposite to the EB GL imbalance (MAVIR BRP working
    # group, 14 Aug 2025); the HU volume rises with the imbalance price in every month from April 2019.
    "HU": [(None, None)],
}

# Categories read from the Baltic TSOs' own Transparency Dashboard (scripts/baltic_download.py) instead of
# ENTSO-E, per country: (dashboard area, {ENTSO-E category: dashboard report}). EE, checked for 2019-2026:
# - imbalance volumes: identical to ENTSO-E from 2020 to Oct 2024 (in ten months of 2019 ENTSO-E differs, mean gap
#   1-7 MWh of about 30); ENTSO-E then has none until 2025-05-27, is
#   patchy until Dec 2025 and holds -1 x the dashboard value in 2025 (inverted sign); in 2026 ENTSO-E differs
#   from the dashboard, and the dashboard volume tracks the imbalance price more closely in every month;
# - imbalance prices: ENTSO-E holds Elering's preliminary price from Aug 2025 (Jul 2025 matches neither);
#   the dashboard's final price is used, its preliminary one only where no final exists yet (the last weeks);
# - balancing prices: ENTSO-E EE mFRR prices end in Oct 2024 and are blank in hours without activation;
#   the dashboard's balancing energy reference price equals them where they exist and is complete 2019-2026.
BALTIC_SOURCES = {
    "EE": (
        "Estonia",
        {
            "imbalance_prices": "imbalance_prices",
            "imbalance_volumes": "imbalance_volumes_v2",
            "activated_balancing_energy_prices": "balancing_energy_prices",
        },
    ),
    # LV: ENTSO-E's price equals the dashboard's (99.9 % of the periods), its volume differs in ten months of 2019 (mean
    # gap 0.4-6 MWh of about 20) and is 0 on 31 Dec 2024, and it has no balancing prices (checked 2026-12-24)
    "LV": (
        "Latvia",
        {
            "imbalance_prices": "imbalance_prices",
            "imbalance_volumes": "imbalance_volumes_v2",
            "activated_balancing_energy_prices": "balancing_energy_prices",
        },
    ),
}
# Until this instant (EE: local midnight 1 April 2025) the dashboard repeats the hourly value in all four
# quarter-hours of the hour (Jan-Mar 2025; hourly rows before). Volumes are MWh per period, so these quarter-hour
# repeats are divided by 4; summed per hour they give the hourly value instead of 4x it. Hourly rows are untouched.
BALTIC_HOURLY_UNTIL = {"EE": datetime(2025, 3, 31, 21, tzinfo=UTC)}

# Categories read from the TSO's own settlement data instead of ENTSO-E (scripts/ems_download.py). RS imbalance price:
# EMS's final settlement price. ENTSO-E equals it in most months (median 99.9% of periods identical) but serves EMS's
# preliminary or other values in 17 of 71 months 2021 - Nov 2026, among them Apr 2023, Mar, Jul and Sep-Nov 2025 and
# every month from July 2026 (MAE 15-51 EUR/MWh). RS is single-priced (Long = Short on ENTSO-E).
# RS imbalance volume: minus the balancing energy EMS activated and the netting exchange (aFRR + mFRR + emergency + IGCC
# import - export). It averages 78-93 MW per year, and its sign fits the side of the day-ahead price on which the imbalance
# price lies in 83-93 % of the hours of every year (rank correlation 0.63-0.83). ENTSO-E's RS volume is not the system
# imbalance: 11-26 MW on average per year, a sign fit of 55 % and a correlation of 0.1-0.2 with EMS's balance (and, from
# 2025, 1-2 h early and 4 x too large). Checked on 2026-12-24 (experiments/data_check/targets_vs_operators.py).
EMS_SOURCES = {"RS": {"imbalance_prices", "imbalance_volumes"}}
# EMS's own final file holds the IGCC import energy in the price field (PRICE_SETTLEMENT = EXCHANGE_SMM_TO_EMS) from
# 2 January to 1 February 2023 (local days); checked on 2026-12-24, no other day has it. ENTSO-E's price is used there:
# it equals EMS's final price in December 2022 and from 2 February 2023.
EMS_BROKEN = (
    datetime(2023, 1, 1, 23, tzinfo=UTC),
    datetime(2023, 2, 1, 23, tzinfo=UTC),
)

# SK imbalance price and system imbalance from OKTE, the settlement operator (scripts/okte_download.py). The price is
# the imbalance settlement price (isp): by decree 207/2023, sec. 19(12), a party pays its imbalance times this price.
# ENTSO-E holds it only until Apr 2023 (77 % and 50 % of Nov and Dec 2021). From May 2023 it equals isp in 42-75 % of the
# quarter-hours of a month: in the first half of 2024 it is the marginal price of balancing energy (96-100 %), from Jul
# 2024 OKTE's "system imbalance price" (sipr), an input to the settlement that is lower when the system is short, with
# the sign flipped in the Short field. ENTSO-E's SK volume is another quantity from Apr 2021 to Jun 2024 (r 0.5-0.97,
# about 1.5 x as large), 0 on 36 days of 2024-25 and wrong in parts of Nov 2024, May 2025 and Mar - Jul 2026.
# Checked per quarter-hour for 2019 - Sep 2026 on 2026-12-24.
OKTE_SOURCES = {"SK": {"imbalance_prices": "isp", "imbalance_volumes": "si"}}

# AT and DE imbalance price and volume and SI volume from the settlement data of the TSOs and of Borzen
# (scripts/apg_download.py, scripts/netztransparenz_download.py and scripts/borzen_import.py list what ENTSO-E holds
# instead). Per country: (directory, {ENTSO-E category: (column, factor)}); the factor gives MWh per quarter-hour with
# + = surplus. ENTSO-E is used where these have no value, which is only the case in the last weeks of the sample.
SETTLEMENT_SOURCES = {
    "AT": (
        APG_DIR,
        {
            "imbalance_prices": ("price", 1.0),
            "imbalance_volumes": ("balance_mw", 0.25),
        },
    ),
    "DE": (
        NETZTRANSPARENZ_DIR,
        {
            "imbalance_prices": ("rebap", 1.0),
            "imbalance_volumes": ("balance_mw", -0.25),
        },
    ),
    "SI": (BORZEN_DIR, {"imbalance_volumes": ("activated_mwh", -1.0)}),
}
# The German series goes back to 2019, but until 21 June 2022 the price was the net cost of balancing energy divided by
# the net balance; since the accession to PICASSO on 22 June 2022 it is built from the platform prices (Federal Network
# Agency, BK6-21-192). The forecasting sample keeps to the present formula. ENTSO-E's German prices start there too.
SETTLEMENT_START = {"DE": datetime(2022, 6, 21, 22, tzinfo=UTC)}

# CH actual load from Swissgrid's measured consumption of the control block (scripts/swissgrid_download.py). ENTSO-E's
# CH actual load equals it (r = 1.000) where it is a measurement, but is 1 h late in 2019 - Aug 2021 and Sep 2023 -
# Dec 2024, a copy of the load forecast Sep 2021 - Dec 2022, and not the measurement in 2026 (r 0.76). Swissgrid covers
# 2019 to the end of its last published month; later periods stay empty.
SWISSGRID_SOURCES = {"CH": {"load"}}

# BE generation per type from Elia's own data (hourly, as on ENTSO-E; scripts/elia_download.py lists the differences). ENTSO-E
# sorted the plants in an outdated way until 30 December 2025 and has wrong values in several months of 2023 and 2025, among
# them July (gas, biomass, oil and other together 230 MW too high) and December 2025 (onshore wind 195 MW too high). Elia's
# data start in 2020, where every type equals ENTSO-E's; 2019 and the types that Elia does not list come from ENTSO-E
ELIA_SOURCES = {"BE": {"generation"}}

# Feature series published with wrong time labels on ENTSO-E (the API serves the same). Checked on 2026-12-05 against
# references with a trusted clock: ERA5 irradiance for solar (morning-ramp timing per day), RTE eCO2mix consumption for
# FR load, the series' own profile in the other years, and the other series of the same file. Per (country, category):
# list of (columns or None for all, start, end, hours); local dates [start, end) or UTC datetimes; the values labelled
# t in the window belong to t + hours, so "1 h late" is -1.
#
# NL wind and solar forecasts, day-ahead and intraday (checked on 2026-12-24 against ERA5 irradiance, the actual solar and
# wind generation, and the hours of sunrise and sunset). The values are hourly means written at the end of their hour and
# interpolated to quarter-hours, which makes them 37.5 min late. Until 2 December 2021 the hours, already in UTC, were
# also converted from local time to UTC, 1 h (winter) or 2 h (summer time) too early in total: 22.5 or 82.5 min early.
# The shifts are the nearest quarter-hours that also fit the data best (measured: winter 10-48 min early, summer 43-102
# min early, since then 16-64 min late). The samples start on 17 February 2020.
_NL_FORECAST_SHIFTS = [
    (
        None,
        datetime(2019, 10, 27, 1, tzinfo=UTC),
        datetime(2020, 3, 29, 1, tzinfo=UTC),
        0.5,
    ),
    (
        None,
        datetime(2020, 3, 29, 1, tzinfo=UTC),
        datetime(2020, 10, 25, 1, tzinfo=UTC),
        1.5,
    ),
    (
        None,
        datetime(2020, 10, 25, 1, tzinfo=UTC),
        datetime(2021, 3, 28, 1, tzinfo=UTC),
        0.5,
    ),
    (
        None,
        datetime(2021, 3, 28, 1, tzinfo=UTC),
        datetime(2021, 10, 31, 1, tzinfo=UTC),
        1.5,
    ),
    (
        None,
        datetime(2021, 10, 31, 1, tzinfo=UTC),
        datetime(2021, 12, 2, 23, tzinfo=UTC),
        0.5,
    ),
    (
        None,
        datetime(2021, 12, 2, 23, tzinfo=UTC),
        datetime(2100, 1, 1, tzinfo=UTC),
        -0.5,
    ),
]
TIME_SHIFTS = {
    ("NL", "wind_and_solar_forecast"): _NL_FORECAST_SHIFTS,
    ("NL", "intraday_wind_and_solar_forecast"): _NL_FORECAST_SHIFTS,
    # whole generation file 1 h late; day by day at first (ERA5 solar ramp +0.7 h on these days, 0.0 between)
    ("FR", "generation"): [
        (None, (2023, 8, 29), (2023, 9, 1), -1),
        (None, (2023, 9, 4), (2023, 9, 7), -1),
        (None, (2023, 9, 9), (2023, 9, 13), -1),
        (None, (2023, 9, 15), (2024, 4, 2), -1),
    ],
    # actual load 1 h late against RTE's consumption (morning ramp +0.6 h against a -0.5 h baseline)
    ("FR", "load"): [
        (None, (2023, 7, 21), (2023, 11, 1), -1),
        (None, (2024, 2, 1), (2024, 4, 1), -1),
    ],
    # wind and solar forecasts 1 h late during summer time 2021 only (CEST labelled as CET)
    ("FR", "wind_and_solar_forecast"): [
        (
            None,
            datetime(2021, 3, 28, 1, tzinfo=UTC),
            datetime(2021, 10, 31, 1, tzinfo=UTC),
            -1,
        )
    ],
    # whole generation file 1 h late from the start of the data to 4 Feb 2020 (ERA5 solar ramp +1.0 h)
    ("SK", "generation"): [(None, (2019, 1, 1), (2020, 2, 5), -1)],
    # solar column only (the other SI types keep their profile): 1 h early until the DST change, 1 h late in Jan-Feb 2026
    ("SI", "generation"): [
        (["generation - Solar - Actual Aggregated"], (2025, 9, 1), (2025, 10, 26), 1),
        (["generation - Solar - Actual Aggregated"], (2026, 1, 1), (2026, 3, 1), -1),
    ],
}

# Periods in which a feature series is not what it claims to be; blanked, so these rows drop out of the samples.
FAKE_VALUES = {
    # CH load forecast: equal to the measured consumption, 1 h late (r = 1.000 against Swissgrid), Sep 2021 - Dec 2022;
    # 1-2 Jan 2023 match neither the forecast nor the measurement
    ("CH", "load_forecast"): [(None, (2021, 9, 1), (2023, 1, 3))],
    # AT day-ahead solar forecast = 2 x the actual solar (r = 1.000) from the start of the data to Feb 2020
    ("AT", "wind_and_solar_forecast"): [
        (["wind_and_solar_forecast - Solar"], (2019, 1, 1), (2020, 3, 1))
    ],
    # partial coverage: CH solar peaks at ~300 MW in 2019 against ~1,800 MW from 2020 (x5.6 relative to ERA5
    # irradiance); EE solar is a constant 0.7 MW without a daily profile until Jan 2020
    ("CH", "generation"): [(["generation - Solar"], (2019, 1, 1), (2020, 1, 1))],
    ("EE", "generation"): [(["generation - Solar"], (2019, 1, 1), (2020, 2, 1))],
}

# Columns not used at all, because they are broken for a large part of the country's training years or another quantity:
# AT intraday solar forecast = 2.0-2.2 x the actual solar (r = 1.000) in 32 of the 36 months 2019-2021;
# CH day-ahead solar forecast is 0.07-0.14 x the actual solar in 2020-2023 (x25 jump in 2024), and the CH day-ahead
# wind forecast is exactly 0 in 2020-2023;
# NL FCR "energy price" = the capacity price of the FCR auction / 4 (equal in every 4-hour block on 2023-10-15, 2024-03-12
# and 2026-05-20, regelleistung.net), the same in both directions. The FR series is an energy price and stays
DROP_COLUMNS = {
    "AT": {"intraday_wind_and_solar_forecast - Solar"},
    "CH": {"wind_and_solar_forecast - Solar", "wind_and_solar_forecast - Wind Onshore"},
    "NL": {
        "activated_balancing_energy_prices - FCR_Up",
        "activated_balancing_energy_prices - FCR_Down",
    },
}

# Series added into one, because the operator moved units from one to another. On 1 January 2021 Elia moved about 400 MW of
# gas, 165 MW of biomass and 26 MW of oil-fired plants from "Other" to their own types (mean generation of 2021), which left
# "Other" close to zero. The sum of the four means the same in all years
MERGE_COLUMNS = {
    "BE": {
        "generation - Thermal and Other - Actual Aggregated": [
            "generation - Biomass - Actual Aggregated",
            "generation - Fossil Gas - Actual Aggregated",
            "generation - Fossil Oil - Actual Aggregated",
            "generation - Other - Actual Aggregated",
        ],
    },
}


def local_instant(country_code, ymd):
    """Local midnight of a (year, month, day) date as a UTC datetime."""
    from zoneinfo import ZoneInfo

    return datetime(*ymd, tzinfo=ZoneInfo(LOCAL_TZ[country_code])).astimezone(UTC)


def fix_volume_sign(df_cat, country_code):
    """Multiplies the volume by -1 in the periods of VOLUME_SIGN_FLIP (see there)."""
    periods = VOLUME_SIGN_FLIP.get(country_code)
    if not periods:
        return df_cat
    ts = pl.col("timestamp").dt.convert_time_zone("UTC")
    flip = pl.lit(False)
    for start, end in periods:
        cond = pl.lit(True)
        if start is not None:
            cond = cond & (ts >= local_instant(country_code, start))
        if end is not None:
            cond = cond & (ts < local_instant(country_code, end))
        flip = flip | cond
    return df_cat.with_columns(
        pl.when(flip).then(-pl.col("value")).otherwise(pl.col("value")).alias("value")
    )


# ENTSO-E passes prices through in the TSO's reporting currency. These series are converted
# to EUR with the ECB daily reference rate (data/reference/ecb_eur_rates.csv, see get_fx_rates.py).
# category -> (currency, UTC instant from which the series is already published in EUR, or None)
LOCAL_CURRENCY = {
    # HU publishes in EUR from local midnight 1 October 2026 (MAVIR's PICASSO accession): imbalance prices were
    # ~36,000 HUF in Sep 2026 against a 192 EUR day-ahead median, then 209 against 246 in Oct 2026
    "HU": {
        "imbalance_prices": ("HUF", datetime(2026, 9, 30, 22)),
        "activated_balancing_energy_prices": ("HUF", datetime(2026, 9, 30, 22)),
        "procured_balancing_capacity": ("HUF", None),
    },
    "PL": {
        "imbalance_prices": ("PLN", None),
        "activated_balancing_energy_prices": ("PLN", None),
        "prices": ("PLN", datetime(2019, 11, 19, 23)),
    },  # day-ahead moved to EUR with SDAC coupling
    "RO": {
        "imbalance_prices": ("RON", None),
        "activated_balancing_energy_prices": ("RON", None),
        "prices": ("RON", datetime(2021, 6, 17, 22)),
    },  # day-ahead moved to EUR with SDAC coupling
    "HR": {"imbalance_prices": ("HRK", datetime(2022, 12, 31, 23))},  # euro adoption
    # CZ imbalance prices are CZK throughout (XML checked 2019-2026). aFRR/mFRR prices were CZK until March 2022 and
    # EUR from April 2022 (RR always EUR); CZ starts in 2024 (TRAIN_START), so only the imbalance prices need converting
    "CZ": {"imbalance_prices": ("CZK", None)},
}
PRICE_COLUMNS = {
    "imbalance_prices": ["Long", "Short"],
    "activated_balancing_energy_prices": ["Price"],
    "prices": ["value"],
    "procured_balancing_capacity": [
        "procured_balancing_capacity - Up - Price",
        "procured_balancing_capacity - Down - Price",
    ],
}

_fx_rates = None


def convert_to_eur(df_cat, cat, country_code):
    """Converts local-currency price columns of a raw ENTSO-E frame to EUR."""
    rule = LOCAL_CURRENCY.get(country_code, {}).get(cat)
    if rule is None:
        return df_cat
    currency, eur_from = rule

    global _fx_rates
    if _fx_rates is None:
        _fx_rates = pl.read_csv(FX_RATES_PATH, try_parse_dates=True)

    df_cat = df_cat.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC")).sort(
        "timestamp"
    )
    rates = (
        _fx_rates.filter(pl.col("currency") == currency)
        .select(
            pl.col("date")
            .cast(pl.Datetime)
            .dt.replace_time_zone("UTC")
            .cast(df_cat.schema["timestamp"])
            .alias("fx_ts"),
            "per_eur",
        )
        .sort("fx_ts")
    )
    # Weekends/holidays carry the last published ECB rate
    df_cat = df_cat.join_asof(
        rates, left_on="timestamp", right_on="fx_ts", strategy="backward"
    )

    is_local = (
        pl.lit(True)
        if eur_from is None
        else pl.col("timestamp") < pl.lit(eur_from).dt.replace_time_zone("UTC")
    )
    cols = [c for c in PRICE_COLUMNS[cat] if c in df_cat.columns]
    missing = df_cat.filter(
        is_local
        & pl.col("per_eur").is_null()
        & pl.any_horizontal([pl.col(c).is_not_null() for c in cols])
    ).height
    if missing:
        raise ValueError(
            f"{country_code}/{cat}: {missing} rows without an {currency} rate"
        )
    df_cat = df_cat.with_columns(
        [
            pl.when(is_local)
            .then(pl.col(c) / pl.col("per_eur"))
            .otherwise(pl.col(c))
            .alias(c)
            for c in cols
        ]
    )
    return df_cat.drop("fx_ts", "per_eur")


def procured_capacity(df, cat):
    """Procured balancing capacity (only HU has it) comes with one (direction, tender id, Price/Volume) column
    triple per tender, and the tender ids differ every year. It is aggregated per direction into the total
    procured volume and its volume-weighted price."""
    import ast

    cols = {c: ast.literal_eval(c) for c in df.columns}
    ts = next(c for c, t in cols.items() if t[0] == "timestamp")
    exprs = [pl.col(ts).dt.convert_time_zone("UTC").alias("timestamp")]
    for direction in sorted({t[0] for t in cols.values() if t[0] != "timestamp"}):
        pairs = [
            (next(p for p, q in cols.items() if q == (d, i, "Price")), c)
            for c, (d, i, kind) in cols.items()
            if d == direction and kind == "Volume"
        ]
        vol = pl.sum_horizontal([pl.col(v) for _, v in pairs])
        reported = pl.any_horizontal([pl.col(v).is_not_null() for _, v in pairs])
        weighted = pl.sum_horizontal([pl.col(p) * pl.col(v) for p, v in pairs])
        exprs += [
            pl.when(reported).then(vol).alias(f"{cat} - {direction} - Volume"),
            pl.when(reported & (vol > 0))
            .then(weighted / vol)
            .alias(f"{cat} - {direction} - Price"),
        ]
    return df.select(exprs).unique(subset=["timestamp"], keep="first")


def spread_repeated_quarters(df, until):
    """Before `until` the source repeats the hourly volume (MWh per hour) in each quarter-hour: divide by 4, so that
    each quarter holds its share and the hour sums to the hourly value (whatever period length is inferred).
    Hours with a single (hourly) row are left as they are."""
    ts = pl.col("timestamp")
    early = (ts < until) & (pl.len().over(ts.dt.truncate("1h")) > 1)
    return df.with_columns(
        [
            pl.when(early).then(pl.col(c) / 4).otherwise(pl.col(c)).alias(c)
            for c in df.columns
            if c != "timestamp"
        ]
    )


def load_baltic(country_code, cat):
    """One category from the Baltic Transparency Dashboard, in the column layout load_entsoe_data builds."""
    area, reports = BALTIC_SOURCES[country_code]
    files = sorted(
        glob.glob(str(BALTIC_DIR / reports[cat] / "year=*" / "data.parquet"))
    )
    if not files:
        raise FileNotFoundError(
            f"no {reports[cat]} in {BALTIC_DIR}; run scripts/baltic_download.py"
        )
    df = pl.concat([pl.read_parquet(f) for f in files]).filter(pl.col("area") == area)
    wide = df.pivot("label", index="timestamp", values="value").sort("timestamp")
    if cat == "imbalance_prices":  # single price: the same value for long and short
        price = pl.coalesce("Final", "Preliminary")
        return wide.select(
            "timestamp", price.alias(f"{cat} - Long"), price.alias(f"{cat} - Short")
        )
    if cat == "imbalance_volumes":
        wide = wide.select("timestamp", pl.col("value").alias(f"{cat} - value"))
        if country_code in BALTIC_HOURLY_UNTIL:
            wide = spread_repeated_quarters(wide, BALTIC_HOURLY_UNTIL[country_code])
        return wide
    if cat == "activated_balancing_energy_prices":
        limit = lambda c: pl.when(pl.col(c).abs() <= BALANCING_PRICE_LIMIT).then(
            pl.col(c)
        )
        return wide.select(
            "timestamp",
            limit("Upward").alias(f"{cat} - reference_Up"),
            limit("Downward").alias(f"{cat} - reference_Down"),
        )
    raise ValueError(f"no Baltic source for {cat}")


def load_ems(cat):
    """RS imbalance price and volume from EMS's settlement data, in the column layout load_entsoe_data builds."""
    files = sorted(glob.glob(str(EMS_DIR / "year=*" / "data.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no EMS data in {EMS_DIR}; run scripts/ems_download.py"
        )
    # upward activation and import are positive: the system was short. The netting fields are empty until December 2021
    activated = pl.col("afrr") + pl.col("mfrr") + pl.col("emergency")
    netted = pl.col("igcc_in").fill_null(0) - pl.col("igcc_out").fill_null(0)
    columns = {
        "imbalance_prices": {"Long": pl.col("price"), "Short": pl.col("price")},
        "imbalance_volumes": {"value": -(activated + netted)},
    }
    if cat not in columns:
        raise ValueError(f"no EMS source for {cat}")
    df = pl.concat([pl.read_parquet(f) for f in files]).sort("timestamp")
    return df.select(
        pl.col("timestamp").dt.convert_time_zone("UTC"),
        *(expr.alias(f"{cat} - {name}") for name, expr in columns[cat].items()),
    ).unique(subset=["timestamp"], keep="last")


def ems_with_entsoe_fallback(ems, entsoe_frames):
    """EMS's price, and ENTSO-E's where EMS's own file is broken (EMS_BROKEN); the frames carry _source_priority."""
    lo, hi = EMS_BROKEN
    broken = (pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi)
    fallback = [
        f.with_columns(pl.col("timestamp").cast(ems.schema["timestamp"])).filter(broken)
        for f in entsoe_frames
    ]
    return [
        *fallback,
        ems.filter(~broken).with_columns(pl.lit(1).alias("_source_priority")),
    ]


def load_okte(cat):
    """SK imbalance price and system imbalance as settled by OKTE, in the column layout load_entsoe_data builds."""
    files = sorted(glob.glob(str(OKTE_DIR / "year=*" / "data.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no OKTE data in {OKTE_DIR}; run scripts/okte_download.py"
        )
    value = pl.col(OKTE_SOURCES["SK"][cat])
    names = ("Long", "Short") if cat == "imbalance_prices" else ("value",)
    df = pl.concat([pl.read_parquet(f) for f in files]).sort("timestamp")
    return df.select(
        pl.col("timestamp").dt.convert_time_zone("UTC"),
        *(value.alias(f"{cat} - {n}") for n in names),
    ).unique(subset=["timestamp"], keep="last")


def load_settlement(country_code, cat):
    """Imbalance price or volume from the operator's settlement data, in the column layout load_entsoe_data builds.
    Periods without a value are left out, so that ENTSO-E's value is used for them."""
    folder, columns = SETTLEMENT_SOURCES[country_code]
    files = sorted(glob.glob(str(folder / "year=*" / "data.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no settlement data in {folder}; run its download script"
        )
    column, factor = columns[cat]
    names = ("Long", "Short") if cat == "imbalance_prices" else ("value",)
    df = (
        pl.concat([pl.read_parquet(f) for f in files])
        .with_columns(pl.col("timestamp").dt.convert_time_zone("UTC"))
        .filter(pl.col(column).is_not_null())
        .sort("timestamp")
    )
    if SETTLEMENT_START.get(country_code):
        df = df.filter(pl.col("timestamp") >= SETTLEMENT_START[country_code])
    return df.select(
        "timestamp", *((pl.col(column) * factor).alias(f"{cat} - {n}") for n in names)
    ).unique(subset=["timestamp"], keep="last")


def load_swissgrid(cat):
    """CH actual load from Swissgrid's measured consumption, in the column layout load_entsoe_data builds."""
    files = sorted(glob.glob(str(SWISSGRID_DIR / "year=*" / "data.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no Swissgrid data in {SWISSGRID_DIR}; run scripts/swissgrid_download.py"
        )
    df = pl.concat([pl.read_parquet(f) for f in files]).sort("timestamp")
    return df.select(
        pl.col("timestamp").dt.convert_time_zone("UTC"),
        pl.col("consumption_mw").alias(f"{cat} - Actual Load"),
    ).unique(subset=["timestamp"], keep="last")


def load_elia(cat):
    """BE generation per type from Elia, in the column layout load_entsoe_data builds."""
    files = sorted(glob.glob(str(ELIA_DIR / "year=*" / "data.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no Elia data in {ELIA_DIR}; run scripts/elia_download.py"
        )
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal")
    return df.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC")).rename(
        {c: f"{cat} - {c} - Actual Aggregated" for c in df.columns if c != "timestamp"}
    )


def with_operator_values(df, operator):
    """The operator's value in every column that both frames have, wherever it has one, and df's value elsewhere."""
    shared = [c for c in operator.columns if c in df.columns and c != "timestamp"]
    operator = operator.select(
        pl.col("timestamp").cast(df.schema["timestamp"]), *shared
    )
    return (
        df.join(operator, on="timestamp", how="full", coalesce=True, suffix="_operator")
        .with_columns(pl.coalesce(f"{c}_operator", c).alias(c) for c in shared)
        .select(df.columns)
        .sort("timestamp")
    )


# Countries whose imbalance price is in OFFICIAL_PRICES_DIR
OFFICIAL_PRICE_COUNTRIES = {"CH", "RO"}


def apply_official_prices(df, country_code):
    """Imbalance prices published by the TSO, in place of ENTSO-E's.

    scripts/official_prices_download.py stores them in the currency of the ENTSO-E series. ENTSO-E's price stays in the
    few quarter-hours that they lack. Differences (compared per quarter-hour, 2026-12-25):
    - RO, Oct 2023 to Oct 2026: Transelectrica's monthly final prices (transelectrica.ro, balancing market settlement
      results). ENTSO-E is one hour late on 31 Oct 2023, 28-31 Oct 2024 and 2025 and 26-31 Oct 2026 (it repeats the last
      hour of the day before), and in Jun 2024 and Mar 2026 it holds values from before the settlement (mean gap 4 and 53
      EUR/MWh). The other differences are small.
    - CH, Jan 2023 to Oct 2026: Swissgrid's prices for balance energy (swissgrid.ch). On 2-5 Jan 2025 ENTSO-E holds one
      price while the settlement had two; 125 other quarter-hours were corrected later (by up to 724 EUR/MWh).
    """
    if country_code not in OFFICIAL_PRICE_COUNTRIES:
        return df
    path = OFFICIAL_PRICES_DIR / f"{country_code}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no {path}; run scripts/official_prices_download.py")
    official = pl.read_parquet(path)
    names = {"long": "imbalance_prices - Long", "short": "imbalance_prices - Short"}
    if not set(names.values()) <= set(df.columns):
        return df
    official = convert_to_eur(
        official.select(
            pl.col("timestamp")
            .dt.convert_time_zone("UTC")
            .cast(df.schema["timestamp"]),
            pl.col("long").alias("Long"),
            pl.col("short").alias("Short"),
        ),
        "imbalance_prices",
        country_code,
    )
    out = df.join(official, on="timestamp", how="left")
    return out.with_columns(
        pl.coalesce("Long", names["long"]).alias(names["long"]),
        pl.coalesce("Short", names["short"]).alias(names["short"]),
    ).select(df.columns)


def _window(country_code, start, end):
    """[start, end) as UTC datetimes; tuples are local dates."""
    lo = local_instant(country_code, start) if isinstance(start, tuple) else start
    hi = local_instant(country_code, end) if isinstance(end, tuple) else end
    ts = pl.col("timestamp").dt.convert_time_zone("UTC")
    return (ts >= lo) & (ts < hi)


def fix_time_labels(df, country_code, cat):
    """Moves the values of TIME_SHIFTS windows to their true time; where they then meet values outside the window
    (as long as the shift, at one end), the values outside it are kept."""
    for cols, start, end, hours in TIME_SHIFTS.get((country_code, cat), []):
        cols = [c for c in (cols or df.columns) if c != "timestamp" and c in df.columns]
        part = df.select("timestamp", *cols)
        inside = _window(country_code, start, end)
        moved = part.filter(inside).with_columns(
            pl.col("timestamp") + pl.duration(minutes=round(60 * hours))
        )
        part = pl.concat([part.filter(~inside), moved]).unique(
            subset=["timestamp"], keep="first"
        )
        df = (
            df.drop(cols)
            .join(part, on="timestamp", how="full", coalesce=True)
            .select(df.columns)
        )
    return df.sort("timestamp")


def merge_columns(df, country_code):
    """Replaces the series of MERGE_COLUMNS by their sum, which is blank where any of them is."""
    for name, parts in MERGE_COLUMNS.get(country_code, {}).items():
        if set(parts) <= set(df.columns):
            total = pl.sum_horizontal(parts)
            complete = pl.all_horizontal(pl.col(c).is_not_null() for c in parts)
            df = df.with_columns(pl.when(complete).then(total).alias(name)).drop(parts)
    return df


def blank_fake_values(df, country_code, cat):
    """Blanks the FAKE_VALUES windows; None means every column of the category (named "{cat} - ...")."""
    for cols, start, end in FAKE_VALUES.get((country_code, cat), []):
        cols = [
            c
            for c in (cols or [c for c in df.columns if c.startswith(f"{cat} - ")])
            if c in df.columns
        ]
        inside = _window(country_code, start, end)
        df = df.with_columns(
            [pl.when(inside).then(None).otherwise(pl.col(c)).alias(c) for c in cols]
        )
    return df


def load_entsoe_data(country_code, is_hourly=False):
    """Loads and joins all available ENTSO-E parquet data for a given country."""
    base_dir = ENTSOE_DIR
    if not base_dir.exists():
        raise FileNotFoundError(f"{base_dir} directory not found.")

    # Sorted, so that the column order of the output never depends on the file system
    categories = sorted(
        d.name
        for d in base_dir.iterdir()
        if d.is_dir() and d.name not in SKIP_CATEGORIES
    )
    start_year = CUTOFF_YEARS.get(country_code, 2019)

    joined_df = None
    for cat in categories:
        if cat == "imbalance_volumes" and country_code in UNUSABLE_VOLUME:
            continue
        # data.parquet is the original/updateable download; fill.parquet holds historical
        # rows added by fill_entsoe_gaps.py.
        pattern = str(
            ENTSOE_DIR / cat / f"country={country_code}" / "year=*" / "*.parquet"
        )
        files = sorted(
            (
                f
                for f in glob.glob(pattern)
                if Path(f).name in {"data.parquet", "fill.parquet"}
            ),
            key=lambda f: {"fill.parquet": 0, "data.parquet": 1}[Path(f).name],
        )
        if not files:
            continue

        dfs = []
        for f in files:
            # Check cutoff year for 15-min transitioned countries
            yr = int(f.split("/")[-2].split("=")[1])
            if not is_hourly and yr < start_year:
                continue
            priority = {
                "fill.parquet": 0,
                "data.parquet": 1,
            }.get(Path(f).name, -1)

            # A file that cannot be read stops the run instead of silently dropping a category
            try:
                df_cat = pl.read_parquet(f)
                if cat == "procured_balancing_capacity":
                    processed = convert_to_eur(
                        procured_capacity(df_cat, cat), cat, country_code
                    )
                    dfs.append(
                        processed.with_columns(
                            pl.lit(priority).alias("_source_priority")
                        )
                    )
                    continue
                df_cat = convert_to_eur(df_cat, cat, country_code)
                if cat == "imbalance_prices" and country_code in SWAPPED_LONG_SHORT:
                    # with_columns evaluates both expressions on the input frame, so this is a swap
                    swapped = pl.col("timestamp").dt.convert_time_zone("UTC") < pl.lit(
                        SWAPPED_LONG_SHORT[country_code]
                    )
                    df_cat = df_cat.with_columns(
                        pl.when(swapped)
                        .then(pl.col("Short"))
                        .otherwise(pl.col("Long"))
                        .alias("Long"),
                        pl.when(swapped)
                        .then(pl.col("Long"))
                        .otherwise(pl.col("Short"))
                        .alias("Short"),
                    )
                if cat == "imbalance_volumes":
                    # BA 2019-2021 files call the column "Imbalance Volume", later ones "value"
                    df_cat = df_cat.rename(
                        {c: "value" for c in df_cat.columns if c == "Imbalance Volume"}
                    )
                    df_cat = fix_volume_sign(df_cat, country_code)
                    if country_code in VOLUME_MW_TO_MWH:
                        mw = pl.col("timestamp").dt.convert_time_zone("UTC") >= pl.lit(
                            VOLUME_MW_TO_MWH[country_code]
                        )
                        df_cat = df_cat.with_columns(
                            pl.when(mw)
                            .then(pl.col("value") / 4)
                            .otherwise(pl.col("value"))
                            .alias("value")
                        )
                for lo, hi in BAD_DATA.get((country_code, cat), []):
                    ts = pl.col("timestamp").dt.convert_time_zone("UTC")
                    bad = (ts >= lo) & (ts < hi)
                    df_cat = df_cat.with_columns(
                        [
                            pl.when(bad).then(None).otherwise(pl.col(c)).alias(c)
                            for c in df_cat.columns
                            if c != "timestamp"
                        ]
                    )

                # Fix pandas multi-index tuple columns saved as strings
                if cat == "activated_balancing_energy_prices":  # noqa: SIM102
                    if (
                        "Direction" in df_cat.columns
                        and "ReserveType" in df_cat.columns
                        and "Price" in df_cat.columns
                    ):
                        df_cat = df_cat.with_columns(
                            pl.when(pl.col("Price").abs() <= BALANCING_PRICE_LIMIT)
                            .then(pl.col("Price"))
                            .alias("Price")
                        ).with_columns(
                            (pl.col("ReserveType") + "_" + pl.col("Direction")).alias(
                                "res_dir"
                            )
                        )
                        df_cat = df_cat.pivot(
                            values="Price",
                            index="timestamp",
                            on="res_dir",
                            aggregate_function="mean",
                        )
                        new_cols = ["timestamp"] + [
                            f"{cat} - {c}" for c in df_cat.columns if c != "timestamp"
                        ]
                        df_cat.columns = new_cols
                        df_cat = df_cat.with_columns(
                            pl.col("timestamp").dt.convert_time_zone("UTC")
                        )
                        dfs.append(
                            df_cat.with_columns(
                                pl.lit(priority).alias("_source_priority")
                            )
                        )
                        continue

                new_cols = []
                for c in df_cat.columns:
                    if c in [
                        "('timestamp', '')",
                        "('timestamp', ' ')",
                        "('timestamp', 'UTC')",
                    ]:
                        new_cols.append("timestamp")
                    elif c.startswith("('") and c.endswith("')"):
                        import ast

                        try:
                            c_tuple = ast.literal_eval(c)
                            new_cols.append(
                                f"{cat} - "
                                + " - ".join([str(x) for x in c_tuple if x]).strip()
                            )
                        except ValueError, SyntaxError:
                            new_cols.append(f"{cat} - {c}")
                    elif c != "timestamp":
                        new_cols.append(f"{cat} - {c}")
                    else:
                        new_cols.append(c)
                df_cat.columns = new_cols

                if "timestamp" not in df_cat.columns:
                    raise ValueError("no timestamp column found")

                df_cat = df_cat.with_columns(
                    pl.col("timestamp").dt.convert_time_zone("UTC")
                )
                df_cat = df_cat.unique(subset=["timestamp"], keep="first")
                dfs.append(
                    df_cat.with_columns(pl.lit(priority).alias("_source_priority"))
                )
            except Exception as e:
                raise RuntimeError(f"Cannot read {f}: {e}") from e

        if cat in BALTIC_SOURCES.get(country_code, (None, {}))[1]:
            dfs = [
                load_baltic(country_code, cat).with_columns(
                    pl.lit(1).alias("_source_priority")
                )
            ]
        if cat in EMS_SOURCES.get(country_code, set()):
            ems = load_ems(cat)
            dfs = (
                ems_with_entsoe_fallback(ems, dfs)
                if cat == "imbalance_prices"
                else [ems.with_columns(pl.lit(1).alias("_source_priority"))]
            )
        if cat in OKTE_SOURCES.get(country_code, {}):
            dfs = [load_okte(cat).with_columns(pl.lit(1).alias("_source_priority"))]
        if cat in SETTLEMENT_SOURCES.get(country_code, (None, {}))[1]:
            settled = load_settlement(country_code, cat)
            dfs = [
                f.with_columns(pl.col("timestamp").cast(settled.schema["timestamp"]))
                for f in dfs
            ] + [settled.with_columns(pl.lit(2).alias("_source_priority"))]
        if cat in SWISSGRID_SOURCES.get(country_code, set()):
            dfs = [
                load_swissgrid(cat).with_columns(pl.lit(1).alias("_source_priority"))
            ]
        if dfs:
            combined_cat_df = pl.concat(dfs, how="diagonal").sort(
                ["timestamp", "_source_priority"]
            )
            # Some TSOs switch header layout between years (PL generation: "Biomass" until 2024,
            # ("Biomass", "Actual Aggregated") from 2025); merge both into one column
            for c in [
                c
                for c in combined_cat_df.columns
                if f"{c} - Actual Aggregated" in combined_cat_df.columns
            ]:
                combined_cat_df = combined_cat_df.with_columns(
                    pl.coalesce(f"{c} - Actual Aggregated", c).alias(
                        f"{c} - Actual Aggregated"
                    )
                ).drop(c)
            combined_cat_df = combined_cat_df.unique(
                subset=["timestamp"], keep="last"
            ).drop("_source_priority")
            combined_cat_df = fix_time_labels(combined_cat_df, country_code, cat)
            combined_cat_df = blank_fake_values(combined_cat_df, country_code, cat)
            if cat == "imbalance_prices":
                combined_cat_df = apply_official_prices(combined_cat_df, country_code)
            if cat in ELIA_SOURCES.get(country_code, set()):
                combined_cat_df = with_operator_values(combined_cat_df, load_elia(cat))
            combined_cat_df = combined_cat_df.drop(
                [
                    c
                    for c in DROP_COLUMNS.get(country_code, ())
                    if c in combined_cat_df.columns
                ]
            )
            combined_cat_df = merge_columns(combined_cat_df, country_code)

            if joined_df is None:
                joined_df = combined_cat_df
            else:
                overlap = set(joined_df.columns).intersection(
                    set(combined_cat_df.columns)
                ) - {"timestamp"}
                combined_cat_df = combined_cat_df.drop(list(overlap))
                joined_df = joined_df.join(
                    combined_cat_df, on="timestamp", how="full", coalesce=True
                )

    if joined_df is not None:
        joined_df = joined_df.sort("timestamp").rename(
            {k: v for k, v in TARGET_RENAME.items() if k in joined_df.columns}
        )
    return joined_df


def load_era5_data(country_code):
    """Loads and joins ERA5 weather data for a country."""
    if country_code not in CC_TO_NAME:
        return None
    name = CC_TO_NAME[country_code]

    files = {
        "temp_mean": WEATHER_DIR / f"{name}_hourly_temperature_2019_2025.csv",
        "temp_std": WEATHER_DIR / f"{name}_hourly_temperature_volatility_2019_2025.csv",
        "ssrd_mean": WEATHER_DIR / f"{name}_hourly_ssrd_2019_2025.csv",
        "ssrd_std": WEATHER_DIR / f"{name}_hourly_ssrd_volatility_2019_2025.csv",
        "10m_wind_speed_mean": WEATHER_DIR
        / f"{name}_hourly_10m_wind_mean_2019_2025.csv",
        "10m_wind_speed_std": WEATHER_DIR / f"{name}_hourly_10m_wind_std_2019_2025.csv",
        "100m_wind_speed_mean": WEATHER_DIR
        / f"{name}_hourly_100m_wind_mean_2019_2025.csv",
        "100m_wind_speed_std": WEATHER_DIR
        / f"{name}_hourly_100m_wind_std_2019_2025.csv",
    }

    joined_weather = None
    for filename in files.values():
        if filename.exists():
            df = pl.read_csv(filename)
            if "datetime" in df.columns:
                df = df.rename({"datetime": "timestamp"})
                df = df.with_columns(
                    pl.col("timestamp").str.strptime(
                        pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False
                    )
                )
                df = df.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))

                if joined_weather is None:
                    joined_weather = df
                else:
                    overlap = set(joined_weather.columns).intersection(
                        set(df.columns)
                    ) - {"timestamp"}
                    df = df.drop(list(overlap))
                    joined_weather = joined_weather.join(
                        df, on="timestamp", how="full", coalesce=True
                    )

    if joined_weather is not None:
        joined_weather = joined_weather.sort("timestamp")
    return joined_weather


def add_time_and_holiday_features(df, country_code, is_hourly):
    """Calendar features on the country's local clock, encoded cyclically so 23:45 sits next to 00:00."""
    local = pl.col("timestamp").dt.convert_time_zone(LOCAL_TZ[country_code])
    qh_of_day = local.dt.hour() * 4 + local.dt.minute() // 15
    df = df.with_columns(
        (2 * np.pi * qh_of_day / 96).sin().alias("qh_of_day_sin"),
        (2 * np.pi * qh_of_day / 96).cos().alias("qh_of_day_cos"),
        # Position within the hour; schedules change on the full hour, so imbalances follow an intra-hour pattern
        (2 * np.pi * (local.dt.minute() // 15) / 4).sin().alias("qh_of_hour_sin"),
        (2 * np.pi * (local.dt.minute() // 15) / 4).cos().alias("qh_of_hour_cos"),
        (2 * np.pi * (local.dt.weekday() - 1) / 7).sin().alias("dayofweek_sin"),
        (2 * np.pi * (local.dt.weekday() - 1) / 7).cos().alias("dayofweek_cos"),
        (local.dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        (2 * np.pi * (local.dt.ordinal_day() - 1) / 365.25)
        .sin()
        .alias("day_of_year_sin"),
        (2 * np.pi * (local.dt.ordinal_day() - 1) / 365.25)
        .cos()
        .alias("day_of_year_cos"),
        local.dt.date().alias("local_date"),
    )
    if is_hourly:
        df = df.drop("qh_of_hour_sin", "qh_of_hour_cos")

    dates = df.select("local_date").unique()
    country_holidays = holidays.country_holidays(country_code, years=range(2018, 2027))
    dates = dates.with_columns(
        pl.Series(
            "is_holiday",
            [int(d in country_holidays) for d in dates["local_date"]],
            dtype=pl.Int8,
        )
    )
    return (
        df.join(dates, on="local_date", how="left").drop("local_date").sort("timestamp")
    )


def timelag_expressions(lags, cols, is_hourly=False):
    if isinstance(lags, int):
        if lags > 0:
            lags = range(1, lags + 1)
        else:
            lags = range(lags, 0)

    exprs = []
    unit_str = "h" if is_hourly else "min"
    step_mult = 1 if is_hourly else 15
    for i in lags:
        for colname in cols:
            exprs.append(
                pl.col(colname)
                .shift(-i)
                .alias(f"{colname}_t{i * step_mult:+} {unit_str}".replace(" ", ""))
            )
    return exprs


# Forward fill bridges at most one hour, e.g. hourly series on the 15-min grid; longer holes stay null
PREPROCESSING_CONFIG = DEFAULT_CONFIG["preprocessing"]
FFILL_LIMIT = {
    False: PREPROCESSING_CONFIG["forward_fill_limit"]["fifteen_minute"],
    True: PREPROCESSING_CONFIG["forward_fill_limit"]["hourly"],
}
MAX_NULL_RATIO = PREPROCESSING_CONFIG["max_null_ratio"]
MAX_DOMINANT_SHARE = PREPROCESSING_CONFIG["max_dominant_share"]
MAX_MEAN_SHIFT = PREPROCESSING_CONFIG["max_mean_shift"]
MAX_ZERO_RUN = timedelta(days=PREPROCESSING_CONFIG["blank_is_zero_max_days"])
GAP_FLAG = timedelta(days=PREPROCESSING_CONFIG["gap_warning_days"])


def report_gaps(df, target_cols, step, country_code, split_ts):
    """Flags holes longer than GAP_FLAG in the target series and writes them to data/processed/.
    split_ts is the start of the dev period."""
    ts = df.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in target_cols])
    ).select("timestamp")
    gaps = (
        ts.with_columns(pl.col("timestamp").shift(1).alias("gap_start"))
        .with_columns((pl.col("timestamp") - pl.col("gap_start")).alias("gap"))
        .filter(pl.col("gap") > step)
        .select("gap_start", pl.col("timestamp").alias("gap_end"), "gap")
    )
    big = gaps.filter(pl.col("gap") > GAP_FLAG)
    for r in big.iter_rows(named=True):
        where = (
            "train"
            if r["gap_end"] < split_ts
            else "dev"
            if r["gap_end"] < TEST_START
            else "test"
        )
        print(
            f"  WARNING {country_code}: {r['gap']} target gap {r['gap_start']} -> {r['gap_end']} ({where} period)"
        )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    gaps.with_columns((pl.col("gap").dt.total_minutes() / 60).alias("gap_hours")).drop(
        "gap"
    ).write_csv(PROCESSED_DIR / f"gaps_{country_code}.csv")
    print(f"  {gaps.height} target gaps in total, {big.height} longer than {GAP_FLAG}")


def select_feature_columns(df, feature_cols, split_ts, eval_end_ts=None):
    """Drops columns that are mostly missing or (quasi-)constant in the train or the dev portion, or whose mean in the
    dev portion lies more than MAX_MEAN_SHIFT training standard deviations from the training mean. Such a jump is a change
    of coverage (CH run-of-river generation x7 on 1 January 2025, NL biomass from 19 to 117 MW): the models would only see
    values they were never trained on, and models that extrapolate linearly would then "explain" the price with them.

    With eval_end_ts (the start of the test period), columns that are mostly missing in the test portion, or that end
    more than MAX_ZERO_RUN before it does, are dropped too. Only availability is checked there, never the values: an
    input the TSO stopped publishing cannot be used by a forecaster in that period, and keeping it would silently remove
    the test rows without it in the final drop of incomplete samples (ES balancing prices in 2026; the EE net position,
    which ends on 8 October 2026)."""
    dev_filter = (
        (pl.col("timestamp") >= split_ts) & (pl.col("timestamp") < eval_end_ts)
        if eval_end_ts
        else (pl.col("timestamp") >= split_ts)
    )
    portions = {
        "train": df.filter(pl.col("timestamp") < split_ts),
        "dev": df.filter(dev_filter),
    }
    test = df.filter(pl.col("timestamp") >= eval_end_ts) if eval_end_ts else df.clear()
    dropped = {"missing": [], "constant": [], "out of range": [], "missing in test": []}
    keep = []
    for c in feature_cols:
        reason = None
        for part in portions.values():
            col = part[c]
            if col.null_count() / part.height > MAX_NULL_RATIO:
                reason = "missing"
                break
            # Rounding catches float noise around a constant (e.g. 1e-19 from averaging zeros)
            values = col.drop_nulls().round(6)
            if (
                values.len() == 0
                or values.value_counts(sort=True)["count"][0] / values.len()
                > MAX_DOMINANT_SHARE
            ):
                reason = "constant"
                break
        if reason is None:
            train, dev = portions["train"][c], portions["dev"][c]
            if abs(dev.mean() - train.mean()) > MAX_MEAN_SHIFT * train.std():
                reason = "out of range"
        if reason is None and test.height:
            published = test.filter(pl.col(c).is_not_null())["timestamp"]
            if (
                published.len() / test.height < 1 - MAX_NULL_RATIO
                or published.max() < test["timestamp"].max() - MAX_ZERO_RUN
            ):
                reason = "missing in test"
        if reason:
            dropped[reason].append(c)
        else:
            keep.append(c)
    for reason, cols in dropped.items():
        print(
            f"  dropped {len(cols)} {reason} columns"
            + (f": {sorted(cols)}" if cols else "")
        )
    return keep


def blanks_to_zero(df, cat_cols, step):
    """Fills the short blanks of the series of one category (generation or balancing-energy prices) with zero.

    ENTSO-E leaves a series blank when nothing happened: a production type that produced nothing (e.g. BE offshore wind
    in calm hours) or a balancing product that was not activated (e.g. CH RR). A blank while the rest of the category
    reports is therefore zero, but only up to MAX_ZERO_RUN. In longer ones the series was not published (AT aFRR prices
    since July 2026, NL aFRR prices since 26 September 2025, RS wind generation until March 2022): they stay null, like
    the rows in which the whole category is missing."""
    if not cat_cols:
        return df
    reported = pl.any_horizontal([pl.col(c).is_not_null() for c in cat_cols])
    return df.with_columns(
        pl.when(
            reported
            & pl.col(c).is_null()
            & (pl.len().over(pl.col(c).is_null().rle_id()) <= MAX_ZERO_RUN // step)
        )
        .then(0.0)
        .otherwise(pl.col(c))
        .alias(c)
        for c in cat_cols
    )


def hourly_energy(df, vol_cols):
    """Imbalance volumes are MWh per settlement period, so an hour is the sum of its periods, not
    their mean. The hourly value is mean x (60 / period length), which equals the sum for complete
    hours and scales up hours with a missing quarter. The period length is the smallest spacing
    within the hour, or within the UTC day when an hour has a single value."""
    out = None
    for c in vol_cols:
        v = (
            df.select("timestamp", c)
            .drop_nulls()
            .sort("timestamp")
            .with_columns(
                pl.col("timestamp").dt.truncate("1h").alias("hour"),
                (pl.col("timestamp").diff().dt.total_minutes()).alias("step"),
            )
        )
        h = v.group_by("hour").agg(
            pl.col(c).mean(),
            pl.col("step").filter(pl.col("timestamp").dt.minute() > 0).min(),
        )
        h = h.with_columns(
            pl.col("step").min().over(pl.col("hour").dt.date()).alias("day_step")
        )
        step = pl.coalesce("step", "day_step", pl.lit(60)).clip(15, 60)
        h = h.select(
            pl.col("hour").alias("timestamp"), (pl.col(c) * 60 / step).alias(c)
        )
        out = (
            h if out is None else out.join(h, on="timestamp", how="full", coalesce=True)
        )
    return out


def known_in_advance(col):
    """Forecasts and day-ahead results are known before t, so they also get future values and are not delayed."""
    return (
        "forecast" in col.lower()
        or "scheduled" in col.lower()
        or col.startswith(("prices - ", "net_position - "))
    )


LAG_SUFFIX = re.compile(r"_t([+-]\d+)(min|h)$")
INTRADAY_PUBLICATION_HOUR = 8  # Brussels time on the delivery day


def latest_published_forecast(X, step):
    """The intraday wind and solar forecast of a day is due on ENTSO-E at 08:00 Brussels time on that day (Reg. (EU)
    543/2013, Art. 14(2)(d)). For the hours before, the published values are close to the actuals (absolute error
    0.2-0.5 of the day-ahead forecast's in DE, ES, FI, PL and PT, against 0.6-1.0 later in the day), so they hold
    information from after the forecast. A forecast made at the end of row t uses the intraday value only if it was due
    by then, and the day-ahead value of the same type and period otherwise. An intraday column without a day-ahead
    counterpart is dropped."""
    made_at = pl.col("timestamp").dt.convert_time_zone("UTC") + step
    exprs, unpaired = [], []
    for c in X.columns:
        if not c.startswith("intraday_wind_and_solar_forecast"):
            continue
        day_ahead = c.removeprefix("intraday_")
        if day_ahead not in X.columns:
            unpaired.append(c)
            continue
        lag = LAG_SUFFIX.search(c)
        minutes = int(lag[1]) * (60 if lag[2] == "h" else 1) if lag else 0
        due = (
            (pl.col("timestamp") + timedelta(minutes=minutes))
            .dt.convert_time_zone("Europe/Brussels")
            .dt.replace(hour=INTRADAY_PUBLICATION_HOUR, minute=0, second=0)
            .dt.convert_time_zone("UTC")
        )
        exprs.append(
            pl.when(made_at >= due)
            .then(pl.col(c))
            .otherwise(pl.col(day_ahead))
            .alias(c)
        )
    if unpaired:
        print(
            f"  dropped {len(unpaired)} intraday forecast columns without a day-ahead forecast"
        )
    return X.with_columns(exprs).drop(unpaired)


def delay_hourly_actuals(df, cols):
    """A value labelled t covers the period [t, t + step) and is treated as known at t. An hourly actual labelled
    hh:00 covers hh:00-hh+1:00, so on the 15-min grid it may only be used from the row of the hour's last quarter
    (hh:45) on; at hh:00-hh:30 it would hold up to 45 minutes of the future. Days on which a series reports only
    on the full hour are hourly for that series: their values are moved to hh:45 and carried over the next three
    quarters (hh+1:00-hh+1:30). 15-min days are left as they are. Needs the regular 15-min grid."""
    day = pl.col("timestamp").dt.date()
    off_hour = pl.col("timestamp").dt.minute() != 0
    exprs, delayed = [], []
    for c in cols:
        hourly = pl.col(c).is_not_null() & (
            (pl.col(c).is_not_null() & off_hour).sum().over(day) == 0
        )
        if not df.select(hourly.any()).item():
            continue
        late = (
            pl.when(hourly)
            .then(pl.col(c))
            .shift(3)
            .fill_null(strategy="forward", limit=3)
        )
        exprs.append(pl.coalesce(pl.when(~hourly).then(pl.col(c)), late).alias(c))
        delayed.append(c)
    print(
        f"  {len(delayed)} actual columns have hourly values, delayed to the end of their hour"
    )
    return df.with_columns(exprs)


def process_country(country_code):
    is_hourly = country_code in HOURLY_COUNTRIES
    mode_str = "1-HOUR" if is_hourly else "15-MINUTE"
    step = timedelta(hours=1) if is_hourly else timedelta(minutes=15)
    print(f"\nProcessing {country_code} in {mode_str} mode...")

    df_entsoe = load_entsoe_data(country_code, is_hourly=is_hourly)
    if df_entsoe is None:
        print(f"No ENTSO-E data found for {country_code}.")
        return

    df_era5 = load_era5_data(country_code)
    weather_cols = (
        set(df_era5.columns) - {"timestamp"} if df_era5 is not None else set()
    )
    if df_era5 is not None:
        df = df_entsoe.join(df_era5, on="timestamp", how="full", coalesce=True)
    else:
        df = df_entsoe

    if country_code in TRAIN_START:
        df = df.filter(pl.col("timestamp") >= TRAIN_START[country_code])
    df = df.filter(pl.col("timestamp") < TEST_END)

    # Resample everything onto the target resolution (hourly countries average their 15-min data)
    vol_cols = [c for c in df.columns if c == VOLUME]
    hourly_volumes = hourly_energy(df, vol_cols) if is_hourly else None
    df = (
        df.with_columns(pl.col("timestamp").dt.truncate("1h" if is_hourly else "15m"))
        .group_by("timestamp")
        .agg(pl.all().mean())
        .sort("timestamp")
    )
    if hourly_volumes is not None:
        df = df.drop(vol_cols).join(hourly_volumes, on="timestamp", how="left")

    # Targets, in a fixed order: long price, short price, volume
    target_cols = [c for c in TARGET_RENAME.values() if c in df.columns]
    if not target_cols:
        print(f"No target columns found for {country_code}. Skipping.")
        return

    # Regular time grid over the span with targets, so that a row shift is exactly one time step
    # and lags across missing periods become null instead of silently reaching back days
    has_target = pl.all_horizontal([pl.col(c).is_not_null() for c in target_cols])
    t_min, t_max = (
        df.filter(has_target)
        .select(
            pl.col("timestamp").min().alias("lo"), pl.col("timestamp").max().alias("hi")
        )
        .row(0)
    )
    grid = pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                t_min, t_max, step, eager=True, time_zone="UTC"
            )
        }
    )
    grid = grid.with_columns(pl.col("timestamp").cast(df.schema["timestamp"]))
    df = grid.join(df, on="timestamp", how="left")

    split_ts = DEV_START
    if t_max < split_ts or t_min >= split_ts:
        print(
            f"Skipping {country_code}: targets run {t_min} → {t_max}, needs data both before and in {split_ts.year}."
        )
        return
    report_gaps(df, target_cols, step, country_code, split_ts)

    df = add_time_and_holiday_features(df, country_code, is_hourly)
    time_features = [c for c in TIME_FEATURES if c in df.columns]
    # The import sum in the raw files only adds the borders reporting at that timestamp; it is rebuilt below
    exclude_cols = {"timestamp", "Situation", "Óraátállítás", "import - sum"}

    feature_cols = [
        c
        for c in df.columns
        if c not in target_cols and c not in time_features and c not in exclude_cols
    ]
    if not is_hourly:
        # Weather is instantaneous (SSRD accumulates over the preceding hour), so only ENTSO-E actuals are delayed
        df = delay_hourly_actuals(
            df,
            [
                c
                for c in feature_cols
                if c not in weather_cols and not known_in_advance(c)
            ],
        )
    for prefix in ["generation - ", "activated_balancing_energy_prices - "]:
        df = blanks_to_zero(df, [c for c in feature_cols if c.startswith(prefix)], step)
    df = df.with_columns(
        [
            pl.col(c).fill_null(strategy="forward", limit=FFILL_LIMIT[is_hourly])
            for c in feature_cols
        ]
    )
    # FAKE_VALUES periods stay missing: blank-means-zero and the forward fill above must not fill them
    for cc, cat in FAKE_VALUES:
        if cc == country_code:
            df = blank_fake_values(df, country_code, cat)

    # Column checks only look at rows that can become samples
    non_time_cols = select_feature_columns(
        df.filter(has_target), feature_cols, split_ts, eval_end_ts=TEST_START
    )
    border_cols = [c for c in non_time_cols if c.startswith("import - ")]
    if border_cols:
        # Total import over the kept borders, only where every border is known (after the 1-hour fill)
        df = df.with_columns(
            pl.when(pl.all_horizontal([pl.col(c).is_not_null() for c in border_cols]))
            .then(pl.sum_horizontal(border_cols))
            .alias("import - sum")
        )
        non_time_cols.append("import - sum")
    df = df.select(
        ["timestamp"]
        + [c for c in time_features if c in df.columns]
        + non_time_cols
        + target_cols
    )
    target_cols_exist = target_cols

    # Sorted lists, never sets: set order changes between Python processes (string hashing is randomised),
    # which used to give every preprocessing run a different column order
    weather_cols_exist = sorted(c for c in non_time_cols if c in weather_cols)
    other_cols = sorted(c for c in non_time_cols if c not in weather_cols)

    # Forecasts and day-ahead results are known in advance, so they also get future values
    forecast_cols = [c for c in other_cols if known_in_advance(c)]
    actual_cols = [c for c in other_cols if not known_in_advance(c)]

    X_exprs = [pl.col("timestamp")]  # Keep timestamp for precise inference alignment
    X_exprs += [pl.col(c) for c in time_features if c in df.columns]
    X_exprs += [pl.col(c) for c in non_time_cols]  # current values (t=0)

    # Lags: 15-min vs Hourly (1/4th of lags rounded up)
    if is_hourly:
        # Backward lags: 5 for targets, 3 for actuals/forecasts/weather
        if weather_cols_exist:
            X_exprs += timelag_expressions(
                range(-3, 0), weather_cols_exist, is_hourly=True
            )
        if forecast_cols:
            X_exprs += timelag_expressions(range(-3, 0), forecast_cols, is_hourly=True)
        if actual_cols:
            X_exprs += timelag_expressions(range(-3, 0), actual_cols, is_hourly=True)
        if target_cols_exist:
            X_exprs += timelag_expressions(
                range(-4, 1), target_cols_exist, is_hourly=True
            )

        # Future forecast lags (1/4th rounded up: 3 forward lags for weather and forecasts)
        if weather_cols_exist:
            X_exprs += timelag_expressions(
                range(1, 4), weather_cols_exist, is_hourly=True
            )
        if forecast_cols:
            X_exprs += timelag_expressions(range(1, 4), forecast_cols, is_hourly=True)

        # Target predictions: 2 forward lags (ceil(5/4) = 2 steps = t+1h, t+2h)
        y_exprs = timelag_expressions(range(1, 3), target_cols_exist, is_hourly=True)
    else:
        # Standard 15-minute lags
        if weather_cols_exist:
            X_exprs += timelag_expressions(
                range(-10, 0), weather_cols_exist, is_hourly=False
            )
        if forecast_cols:
            X_exprs += timelag_expressions(
                range(-10, 0), forecast_cols, is_hourly=False
            )
        if actual_cols:
            X_exprs += timelag_expressions(range(-10, 0), actual_cols, is_hourly=False)
        if target_cols_exist:
            X_exprs += timelag_expressions(
                range(-19, 1), target_cols_exist, is_hourly=False
            )

        if weather_cols_exist:
            X_exprs += timelag_expressions(
                range(1, 11), weather_cols_exist, is_hourly=False
            )
        if forecast_cols:
            X_exprs += timelag_expressions(range(1, 11), forecast_cols, is_hourly=False)

        y_exprs = timelag_expressions(range(1, 6), target_cols_exist, is_hourly=False)

    X = latest_published_forecast(df.select(X_exprs), step)
    y = df.select(y_exprs)

    # Rows that have every target, before incomplete feature rows are dropped (for the report below)
    split_of = (
        pl.when(pl.col("timestamp") < DEV_START)
        .then(pl.lit("train"))
        .when(pl.col("timestamp") < TEST_START)
        .then(pl.lit("dev"))
        .otherwise(pl.lit("test"))
    )
    with_targets = (
        X.select("timestamp")
        .hstack(y)
        .drop_nulls()
        .group_by(split_of.alias("split"))
        .len()
    )
    combined = X.hstack(y).drop_nulls()
    # Features in sorted order, so the model input layout is the same in every run
    X = combined.select(
        ["timestamp", *sorted(c for c in X.columns if c != "timestamp")]
    )
    y = combined.select(y.columns)

    kept = combined.group_by(split_of.alias("split")).len()
    report = with_targets.join(kept, on="split", how="left", suffix="_kept").fill_null(
        0
    )
    for split in ("train", "dev", "test"):
        row = report.filter(pl.col("split") == split)
        n_targets, n_kept = (row.row(0)[1], row.row(0)[2]) if row.height else (0, 0)
        print(f"  {split}: {n_kept} samples kept of {n_targets} with targets")
        if n_targets and n_kept < 0.8 * n_targets:
            print(
                f"  WARNING {country_code}: incomplete features remove "
                f"{1 - n_kept / n_targets:.0%} of the {split} rows"
            )

    out_dir = PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    X.write_parquet(out_dir / f"X_{country_code}.parquet")
    y.write_parquet(out_dir / f"y_{country_code}.parquet")
    print(f"Saved {country_code}: X shape {X.shape}, y shape {y.shape}")


if __name__ == "__main__":
    imbalance_dirs = sorted(
        glob.glob(str(ENTSOE_DIR / "imbalance_prices" / "country=*"))
    )
    countries = [Path(d).name.split("=")[1] for d in imbalance_dirs]
    if len(sys.argv) > 1:  # optional subset: python scripts/preprocess_all.py DE,FR
        countries = sys.argv[1].split(",")
    # A series that is not on disk would silently be left out of the features
    if incomplete := missing_series(countries):
        sys.exit(
            "Raw data are missing, scripts/download_data.py downloads them:\n"
            + "\n".join(
                f"  {row['country']} {row['series']} {' '.join(map(str, absent))}"
                for row, absent in incomplete
            )
        )
    for cc in countries:
        if cc in EXCLUDED_COUNTRIES:
            print(f"\nSkipping {cc}: {EXCLUDED_COUNTRIES[cc]}")
            for stale in (
                PROCESSED_DIR / f"X_{cc}.parquet",
                PROCESSED_DIR / f"y_{cc}.parquet",
            ):
                stale.unlink(missing_ok=True)
            continue
        process_country(cc)
