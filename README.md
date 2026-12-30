# flare-24h

![The Sun during the X5.8 flare of 11 May 2024, NASA/SDO](pictures/cover.webp)

Will a sunspot group produce a strong solar flare (class M or X) in the next 24 hours?

The model learns from one solar cycle and is tested on the next one. That is the hard version of the problem: random splits mix images of the same sunspot group into training and testing, which makes scores look much better than they are.

![Skill of each method and the quality of the probabilities](results/skill.png)

## Result

Trained on regions first seen in 2010-2014, settings chosen on 2015-2019, tested on 2020-2024 (solar cycle 25): 14,040 snapshots of 848 regions, 727 of them followed by an M or X flare within 24 hours.

| Method | True skill statistic | 95% range | Flares caught | False alarms |
|---|---|---|---|---|
| Flared in the last 24 h, so it will again | 0.484 | 0.425 to 0.543 | 371 of 727 | 347 |
| One magnetic number (R value) | 0.704 | 0.667 to 0.738 | 673 of 727 | 2,948 |
| Logistic regression | 0.737 | 0.699 to 0.769 | 668 of 727 | 2,416 |
| Boosted trees, magnetic field only | 0.681 | 0.650 to 0.708 | 698 of 727 | 3,710 |
| **Boosted trees, magnetic field and flare history** | **0.753** | 0.720 to 0.785 | 655 of 727 | 1,975 |

The true skill statistic is the hit rate minus the false alarm rate. Always giving the same answer scores 0.

What this shows:

- The best model is only slightly ahead of logistic regression, and their ranges overlap. Most of the signal is in a few physical quantities, not in the choice of model.
- Without flare history, boosted trees do worse on the new cycle than a single magnetic number.
- About 3 of 4 warnings are false alarms. Strong flares are rare, so this is normal for the problem, but it matters to anyone who would act on a warning.
- As probabilities, the forecasts are 35% better than always quoting the average rate (Brier skill 0.352).

## Data

- Magnetic field summaries of sunspot groups (SHARP keywords) from the HMI instrument on NASA's Solar Dynamics Observatory, every 6 hours, 2010 to 2024, from [JSOC](http://jsoc.stanford.edu).
- The NOAA flare list through the [Heliophysics Event Knowledgebase](https://www.lmsal.com/hek/).

Three details that change the answer if they are missed:

1. Until December 2019, NOAA multiplied flare strength by 0.7. The code divides it out, so that "M class" means the same in both cycles.
2. Snapshots more than 65 degrees from the centre of the Sun are dropped, because the magnetic measurements are not reliable there.
3. All snapshots of one region stay on the same side of the split, and the error ranges come from resampling whole regions.

## Run it

```
pip install -r requirements.txt
pytest
python flare.py
```

It downloads the data, trains on a CPU and writes `results/`. The whole run takes about 12 minutes.

## Limits

- Only regions with a NOAA number inside 65 degrees are covered, so flares near the edge of the Sun are not forecast.
- The warning level was chosen for the best true skill statistic. A user who finds false alarms expensive should choose a higher level.
- The inputs are the final science data. A live forecast would have to use the near-real-time version.
