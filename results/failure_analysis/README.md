# Failure analysis of the 19-class models

Official val (975 images), 640 x 640, all 19 output channels; **bold** = the 7 defect classes (mIoU 7 = their mean, read from the same 19-class output).
Method and definitions: the docstring of `scripts/experiments/analyze_models.py`. One seed per model. All numbers are on the official val, which is also
where the "best epoch" checkpoints were selected (optimistic for those rows). Validation results, not test results.

## 1. Prediction threshold (%)
| Model | mIoU 19 at 0.5 | mIoU 7 at 0.5 | mean P / R 19 at 0.5 | per-class tau, cross-fitted: mIoU 19 | ... mIoU 7 | one global tau, cross-fitted: mIoU 19 | per-class tau tuned on full val (optimistic): mIoU 19 |
|---|---|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (best epoch) | **49.01** | **44.56** | 71.53 / 57.56 | 49.25 ± 0.10 | 44.69 ± 0.25 | 49.42 | 49.59 |
| DINOv2-L/14 + UPerNet (epoch 80) | **48.82** | **44.35** | 71.72 / 57.22 | 49.20 ± 0.11 | 44.63 ± 0.22 | 49.31 | 49.53 |
| SegFormer-B2 (best epoch) | **42.31** | **39.22** | 64.87 / 52.35 | 42.31 ± 0.17 | 39.13 ± 0.39 | 42.49 | 42.87 |
| SegFormer-B2 (epoch 80) | **42.11** | **38.80** | 65.53 / 51.53 | 42.28 ± 0.14 | 38.83 ± 0.38 | 42.39 | 42.79 |
| U-Net R50 (best epoch) | **35.72** | **33.98** | 59.20 / 44.99 | 35.97 ± 0.11 | 34.04 ± 0.20 | 35.92 | 36.17 |
| U-Net R50 (epoch 80) | **35.68** | **34.09** | 59.97 / 44.52 | 36.02 ± 0.11 | 34.16 ± 0.18 | 35.93 | 36.21 |
| DeepLabV3+ R50 (best epoch) | **37.70** | **34.17** | 58.11 / 49.90 | 37.93 ± 0.17 | 34.24 ± 0.27 | 37.78 | 38.48 |
| DeepLabV3+ R50 (epoch 80) | **37.36** | **35.40** | 61.24 / 46.84 | 37.70 ± 0.15 | 35.20 ± 0.30 | 37.66 | 38.24 |

## 2. Defect size: label regions detected (2-px tolerance), by region area as a share of the image
| Model | Class | < 0.05 % | 0.05-0.5 % | 0.5-5 % | >= 5 % |
|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (best epoch) | **Crack** | 16 % (n=37) | 37 % (n=241) | 58 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 40 % (n=10) | 64 % (n=36) |
|  | Wetspot | 8 % (n=12) | 20 % (n=20) | 34 % (n=73) | 37 % (n=113) |
|  | **Efflorescence** | 26 % (n=31) | 40 % (n=151) | 53 % (n=230) | 55 % (n=86) |
|  | **Rust** | 42 % (n=560) | 64 % (n=749) | 72 % (n=374) | 77 % (n=94) |
|  | Rockpocket | - | 8 % (n=36) | 29 % (n=42) | 23 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 62 % (n=53) | 83 % (n=135) |
|  | **Cavity** | 21 % (n=767) | 32 % (n=284) | 13 % (n=67) | 16 % (n=25) |
|  | **Spalling** | 6 % (n=172) | 23 % (n=601) | 46 % (n=468) | 76 % (n=130) |
|  | Graffiti | 0 % (n=5) | 62 % (n=78) | 82 % (n=121) | 89 % (n=110) |
|  | Weathering | 0 % (n=10) | 18 % (n=39) | 33 % (n=161) | 53 % (n=349) |
|  | Restformwork | 43 % (n=7) | 35 % (n=31) | 52 % (n=103) | 58 % (n=26) |
|  | **ExposedRebars** | 57 % (n=69) | 79 % (n=124) | 88 % (n=48) | 100 % (n=1) |
|  | Bearing | 39 % (n=31) | 55 % (n=38) | 80 % (n=35) | 85 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 58 % (n=19) | 94 % (n=35) |
|  | Drainage | 17 % (n=83) | 57 % (n=58) | 79 % (n=56) | 85 % (n=47) |
|  | PEquipment | - | 73 % (n=22) | 77 % (n=64) | 90 % (n=125) |
|  | JTape | 0 % (n=4) | 65 % (n=20) | 60 % (n=100) | 64 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 10 % (n=21) | 5 % (n=22) |
| DINOv2-L/14 + UPerNet (epoch 80) | **Crack** | 14 % (n=37) | 34 % (n=241) | 55 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 40 % (n=10) | 64 % (n=36) |
|  | Wetspot | 8 % (n=12) | 15 % (n=20) | 33 % (n=73) | 37 % (n=113) |
|  | **Efflorescence** | 29 % (n=31) | 40 % (n=151) | 54 % (n=230) | 53 % (n=86) |
|  | **Rust** | 40 % (n=560) | 63 % (n=749) | 72 % (n=374) | 77 % (n=94) |
|  | Rockpocket | - | 8 % (n=36) | 29 % (n=42) | 23 % (n=13) |
|  | Hollowareas | - | 20 % (n=5) | 64 % (n=53) | 85 % (n=135) |
|  | **Cavity** | 18 % (n=767) | 31 % (n=284) | 13 % (n=67) | 16 % (n=25) |
|  | **Spalling** | 7 % (n=172) | 23 % (n=601) | 45 % (n=468) | 74 % (n=130) |
|  | Graffiti | 0 % (n=5) | 59 % (n=78) | 80 % (n=121) | 89 % (n=110) |
|  | Weathering | 0 % (n=10) | 18 % (n=39) | 33 % (n=161) | 51 % (n=349) |
|  | Restformwork | 43 % (n=7) | 35 % (n=31) | 52 % (n=103) | 58 % (n=26) |
|  | **ExposedRebars** | 57 % (n=69) | 78 % (n=124) | 88 % (n=48) | 100 % (n=1) |
|  | Bearing | 39 % (n=31) | 55 % (n=38) | 80 % (n=35) | 85 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 58 % (n=19) | 91 % (n=35) |
|  | Drainage | 16 % (n=83) | 59 % (n=58) | 79 % (n=56) | 85 % (n=47) |
|  | PEquipment | - | 73 % (n=22) | 78 % (n=64) | 90 % (n=125) |
|  | JTape | 0 % (n=4) | 70 % (n=20) | 60 % (n=100) | 64 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 10 % (n=21) | 5 % (n=22) |
| SegFormer-B2 (best epoch) | **Crack** | 5 % (n=37) | 33 % (n=241) | 53 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 30 % (n=10) | 44 % (n=36) |
|  | Wetspot | 8 % (n=12) | 0 % (n=20) | 21 % (n=73) | 36 % (n=113) |
|  | **Efflorescence** | 13 % (n=31) | 27 % (n=151) | 50 % (n=230) | 50 % (n=86) |
|  | **Rust** | 33 % (n=560) | 59 % (n=749) | 69 % (n=374) | 66 % (n=94) |
|  | Rockpocket | - | 6 % (n=36) | 19 % (n=42) | 15 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 53 % (n=53) | 72 % (n=135) |
|  | **Cavity** | 30 % (n=767) | 36 % (n=284) | 10 % (n=67) | 16 % (n=25) |
|  | **Spalling** | 1 % (n=172) | 12 % (n=601) | 35 % (n=468) | 71 % (n=130) |
|  | Graffiti | 0 % (n=5) | 42 % (n=78) | 64 % (n=121) | 83 % (n=110) |
|  | Weathering | 0 % (n=10) | 3 % (n=39) | 19 % (n=161) | 46 % (n=349) |
|  | Restformwork | 0 % (n=7) | 29 % (n=31) | 42 % (n=103) | 50 % (n=26) |
|  | **ExposedRebars** | 39 % (n=69) | 73 % (n=124) | 75 % (n=48) | 0 % (n=1) |
|  | Bearing | 6 % (n=31) | 24 % (n=38) | 71 % (n=35) | 84 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 32 % (n=19) | 74 % (n=35) |
|  | Drainage | 2 % (n=83) | 31 % (n=58) | 71 % (n=56) | 77 % (n=47) |
|  | PEquipment | - | 64 % (n=22) | 77 % (n=64) | 86 % (n=125) |
|  | JTape | 0 % (n=4) | 35 % (n=20) | 53 % (n=100) | 54 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 0 % (n=21) | 5 % (n=22) |
| SegFormer-B2 (epoch 80) | **Crack** | 5 % (n=37) | 32 % (n=241) | 52 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 30 % (n=10) | 47 % (n=36) |
|  | Wetspot | 8 % (n=12) | 5 % (n=20) | 23 % (n=73) | 35 % (n=113) |
|  | **Efflorescence** | 13 % (n=31) | 31 % (n=151) | 50 % (n=230) | 50 % (n=86) |
|  | **Rust** | 30 % (n=560) | 57 % (n=749) | 66 % (n=374) | 64 % (n=94) |
|  | Rockpocket | - | 3 % (n=36) | 19 % (n=42) | 15 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 51 % (n=53) | 70 % (n=135) |
|  | **Cavity** | 28 % (n=767) | 33 % (n=284) | 10 % (n=67) | 16 % (n=25) |
|  | **Spalling** | 1 % (n=172) | 12 % (n=601) | 36 % (n=468) | 72 % (n=130) |
|  | Graffiti | 0 % (n=5) | 46 % (n=78) | 64 % (n=121) | 83 % (n=110) |
|  | Weathering | 0 % (n=10) | 3 % (n=39) | 16 % (n=161) | 48 % (n=349) |
|  | Restformwork | 0 % (n=7) | 32 % (n=31) | 43 % (n=103) | 50 % (n=26) |
|  | **ExposedRebars** | 35 % (n=69) | 71 % (n=124) | 73 % (n=48) | 0 % (n=1) |
|  | Bearing | 6 % (n=31) | 29 % (n=38) | 71 % (n=35) | 84 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 32 % (n=19) | 74 % (n=35) |
|  | Drainage | 2 % (n=83) | 28 % (n=58) | 64 % (n=56) | 77 % (n=47) |
|  | PEquipment | - | 64 % (n=22) | 75 % (n=64) | 85 % (n=125) |
|  | JTape | 0 % (n=4) | 40 % (n=20) | 52 % (n=100) | 54 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 5 % (n=21) | 9 % (n=22) |
| U-Net R50 (best epoch) | **Crack** | 8 % (n=37) | 25 % (n=241) | 45 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 20 % (n=10) | 56 % (n=36) |
|  | Wetspot | 0 % (n=12) | 15 % (n=20) | 23 % (n=73) | 34 % (n=113) |
|  | **Efflorescence** | 0 % (n=31) | 20 % (n=151) | 38 % (n=230) | 42 % (n=86) |
|  | **Rust** | 15 % (n=560) | 46 % (n=749) | 57 % (n=374) | 55 % (n=94) |
|  | Rockpocket | - | 3 % (n=36) | 19 % (n=42) | 23 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 30 % (n=53) | 67 % (n=135) |
|  | **Cavity** | 22 % (n=767) | 27 % (n=284) | 9 % (n=67) | 12 % (n=25) |
|  | **Spalling** | 1 % (n=172) | 8 % (n=601) | 30 % (n=468) | 63 % (n=130) |
|  | Graffiti | 0 % (n=5) | 47 % (n=78) | 50 % (n=121) | 76 % (n=110) |
|  | Weathering | 0 % (n=10) | 8 % (n=39) | 10 % (n=161) | 45 % (n=349) |
|  | Restformwork | 0 % (n=7) | 29 % (n=31) | 37 % (n=103) | 42 % (n=26) |
|  | **ExposedRebars** | 19 % (n=69) | 60 % (n=124) | 73 % (n=48) | 0 % (n=1) |
|  | Bearing | 16 % (n=31) | 26 % (n=38) | 66 % (n=35) | 71 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 42 % (n=19) | 63 % (n=35) |
|  | Drainage | 0 % (n=83) | 26 % (n=58) | 59 % (n=56) | 51 % (n=47) |
|  | PEquipment | - | 55 % (n=22) | 69 % (n=64) | 80 % (n=125) |
|  | JTape | 0 % (n=4) | 50 % (n=20) | 47 % (n=100) | 43 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 0 % (n=21) | 14 % (n=22) |
| U-Net R50 (epoch 80) | **Crack** | 11 % (n=37) | 24 % (n=241) | 46 % (n=172) | 17 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 20 % (n=10) | 56 % (n=36) |
|  | Wetspot | 0 % (n=12) | 15 % (n=20) | 21 % (n=73) | 30 % (n=113) |
|  | **Efflorescence** | 0 % (n=31) | 21 % (n=151) | 39 % (n=230) | 41 % (n=86) |
|  | **Rust** | 15 % (n=560) | 46 % (n=749) | 57 % (n=374) | 55 % (n=94) |
|  | Rockpocket | - | 6 % (n=36) | 19 % (n=42) | 23 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 28 % (n=53) | 67 % (n=135) |
|  | **Cavity** | 21 % (n=767) | 28 % (n=284) | 10 % (n=67) | 12 % (n=25) |
|  | **Spalling** | 2 % (n=172) | 8 % (n=601) | 32 % (n=468) | 65 % (n=130) |
|  | Graffiti | 0 % (n=5) | 45 % (n=78) | 52 % (n=121) | 75 % (n=110) |
|  | Weathering | 0 % (n=10) | 0 % (n=39) | 11 % (n=161) | 46 % (n=349) |
|  | Restformwork | 0 % (n=7) | 29 % (n=31) | 37 % (n=103) | 42 % (n=26) |
|  | **ExposedRebars** | 19 % (n=69) | 60 % (n=124) | 73 % (n=48) | 0 % (n=1) |
|  | Bearing | 13 % (n=31) | 26 % (n=38) | 63 % (n=35) | 69 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 37 % (n=19) | 63 % (n=35) |
|  | Drainage | 0 % (n=83) | 24 % (n=58) | 59 % (n=56) | 51 % (n=47) |
|  | PEquipment | - | 64 % (n=22) | 67 % (n=64) | 80 % (n=125) |
|  | JTape | 25 % (n=4) | 40 % (n=20) | 48 % (n=100) | 43 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 0 % (n=21) | 14 % (n=22) |
| DeepLabV3+ R50 (best epoch) | **Crack** | 5 % (n=37) | 27 % (n=241) | 45 % (n=172) | 0 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 20 % (n=10) | 53 % (n=36) |
|  | Wetspot | 0 % (n=12) | 10 % (n=20) | 12 % (n=73) | 27 % (n=113) |
|  | **Efflorescence** | 6 % (n=31) | 15 % (n=151) | 33 % (n=230) | 38 % (n=86) |
|  | **Rust** | 18 % (n=560) | 43 % (n=749) | 54 % (n=374) | 59 % (n=94) |
|  | Rockpocket | - | 3 % (n=36) | 17 % (n=42) | 23 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 28 % (n=53) | 69 % (n=135) |
|  | **Cavity** | 20 % (n=767) | 21 % (n=284) | 9 % (n=67) | 24 % (n=25) |
|  | **Spalling** | 2 % (n=172) | 6 % (n=601) | 33 % (n=468) | 65 % (n=130) |
|  | Graffiti | 0 % (n=5) | 40 % (n=78) | 48 % (n=121) | 75 % (n=110) |
|  | Weathering | 0 % (n=10) | 3 % (n=39) | 12 % (n=161) | 44 % (n=349) |
|  | Restformwork | 71 % (n=7) | 19 % (n=31) | 33 % (n=103) | 54 % (n=26) |
|  | **ExposedRebars** | 7 % (n=69) | 44 % (n=124) | 60 % (n=48) | 0 % (n=1) |
|  | Bearing | 6 % (n=31) | 18 % (n=38) | 54 % (n=35) | 87 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 26 % (n=19) | 57 % (n=35) |
|  | Drainage | 0 % (n=83) | 14 % (n=58) | 54 % (n=56) | 72 % (n=47) |
|  | PEquipment | - | 45 % (n=22) | 59 % (n=64) | 82 % (n=125) |
|  | JTape | 0 % (n=4) | 35 % (n=20) | 49 % (n=100) | 39 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 5 % (n=21) | 9 % (n=22) |
| DeepLabV3+ R50 (epoch 80) | **Crack** | 5 % (n=37) | 26 % (n=241) | 44 % (n=172) | 0 % (n=6) |
|  | **ACrack** | - | 0 % (n=1) | 30 % (n=10) | 50 % (n=36) |
|  | Wetspot | 0 % (n=12) | 15 % (n=20) | 22 % (n=73) | 32 % (n=113) |
|  | **Efflorescence** | 6 % (n=31) | 13 % (n=151) | 30 % (n=230) | 43 % (n=86) |
|  | **Rust** | 17 % (n=560) | 44 % (n=749) | 56 % (n=374) | 53 % (n=94) |
|  | Rockpocket | - | 0 % (n=36) | 14 % (n=42) | 8 % (n=13) |
|  | Hollowareas | - | 0 % (n=5) | 26 % (n=53) | 69 % (n=135) |
|  | **Cavity** | 23 % (n=767) | 25 % (n=284) | 16 % (n=67) | 20 % (n=25) |
|  | **Spalling** | 0 % (n=172) | 7 % (n=601) | 34 % (n=468) | 65 % (n=130) |
|  | Graffiti | 0 % (n=5) | 41 % (n=78) | 53 % (n=121) | 75 % (n=110) |
|  | Weathering | 0 % (n=10) | 3 % (n=39) | 12 % (n=161) | 42 % (n=349) |
|  | Restformwork | 29 % (n=7) | 29 % (n=31) | 30 % (n=103) | 54 % (n=26) |
|  | **ExposedRebars** | 38 % (n=69) | 58 % (n=124) | 67 % (n=48) | 0 % (n=1) |
|  | Bearing | 10 % (n=31) | 29 % (n=38) | 57 % (n=35) | 82 % (n=55) |
|  | EJoint | - | 0 % (n=2) | 26 % (n=19) | 60 % (n=35) |
|  | Drainage | 0 % (n=83) | 24 % (n=58) | 59 % (n=56) | 66 % (n=47) |
|  | PEquipment | - | 45 % (n=22) | 69 % (n=64) | 78 % (n=125) |
|  | JTape | 0 % (n=4) | 50 % (n=20) | 44 % (n=100) | 36 % (n=28) |
|  | WConccor | 0 % (n=5) | 0 % (n=3) | 5 % (n=21) | 9 % (n=22) |

## 3. Crack width: centre-line recall / precision (%, 2-px tolerance) by local width in px of the 640 grid
Label crack centre line by width: 1 px: 3 % · 2-3 px: 8 % · 4-7 px: 32 % · 8-15 px: 41 % · >= 16 px: 16 %.
| Model | 1 px | 2-3 px | 4-7 px | 8-15 px | >= 16 px |
|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (best epoch) | 33 / 44 | 49 / 50 | 52 / 64 | 64 / 76 | 52 / 74 |
| DINOv2-L/14 + UPerNet (epoch 80) | 30 / 43 | 46 / 55 | 49 / 67 | 61 / 77 | 49 / 76 |
| SegFormer-B2 (best epoch) | 21 / 31 | 37 / 38 | 47 / 48 | 59 / 72 | 50 / 72 |
| SegFormer-B2 (epoch 80) | 21 / 34 | 36 / 39 | 47 / 49 | 58 / 74 | 48 / 72 |
| U-Net R50 (best epoch) | 20 / 36 | 33 / 37 | 41 / 44 | 53 / 70 | 45 / 79 |
| U-Net R50 (epoch 80) | 20 / 25 | 32 / 34 | 40 / 45 | 53 / 71 | 44 / 80 |
| DeepLabV3+ R50 (best epoch) | 19 / 31 | 36 / 33 | 43 / 44 | 52 / 73 | 43 / 78 |
| DeepLabV3+ R50 (epoch 80) | 21 / 39 | 37 / 39 | 43 / 49 | 53 / 75 | 44 / 75 |

## 4. Errors per class at 0.5
| Model | Class | label px missed | predicted px wrong | missed px with no class predicted (share of missed) | missed px predicted as (top 3 other classes, share of label px) |
|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (best epoch) | **Crack** | 56.03 % | 42.57 % | 60.46 % | Weathering (10.0 %), Hollowareas (4.9 %), ACrack (4.4 %) |
|  | **ACrack** | 31.04 % | 23.20 % | 52.13 % | Weathering (10.6 %), Hollowareas (6.6 %), Crack (1.6 %) |
|  | Wetspot | 67.59 % | 37.81 % | 39.22 % | Weathering (37.0 %), Hollowareas (2.8 %), Rust (1.8 %) |
|  | **Efflorescence** | 48.85 % | 25.47 % | 65.27 % | Weathering (11.6 %), Hollowareas (1.9 %), Rust (1.7 %) |
|  | **Rust** | 39.41 % | 23.98 % | 58.95 % | Weathering (6.4 %), Spalling (2.8 %), Hollowareas (2.3 %) |
|  | Rockpocket | 78.93 % | 56.60 % | 39.28 % | Spalling (34.7 %), Hollowareas (17.0 %), Weathering (12.2 %) |
|  | Hollowareas | 22.74 % | 17.68 % | 71.25 % | Weathering (3.2 %), Spalling (1.9 %), Wetspot (0.9 %) |
|  | **Cavity** | 71.85 % | 37.62 % | 72.41 % | Weathering (10.4 %), Hollowareas (5.0 %), Wetspot (4.5 %) |
|  | **Spalling** | 40.19 % | 30.63 % | 66.41 % | Weathering (7.7 %), Hollowareas (2.9 %), Wetspot (1.3 %) |
|  | Graffiti | 28.85 % | 10.32 % | 80.67 % | Weathering (2.3 %), Hollowareas (1.2 %), ACrack (1.0 %) |
|  | Weathering | 45.20 % | 32.49 % | 82.70 % | ACrack (1.2 %), Hollowareas (1.2 %), Wetspot (1.1 %) |
|  | Restformwork | 50.95 % | 25.27 % | 54.91 % | Weathering (10.4 %), Spalling (5.9 %), Wetspot (2.5 %) |
|  | **ExposedRebars** | 29.09 % | 27.51 % | 9.77 % | Rust (18.1 %), Spalling (17.8 %), Hollowareas (5.8 %) |
|  | Bearing | 15.38 % | 8.96 % | 61.33 % | EJoint (3.4 %), Rust (2.1 %), Weathering (0.5 %) |
|  | EJoint | 14.57 % | 13.17 % | 75.31 % | JTape (1.7 %), Weathering (0.7 %), Rust (0.6 %) |
|  | Drainage | 15.89 % | 17.17 % | 87.65 % | Weathering (1.4 %), Rust (0.6 %), Wetspot (0.1 %) |
|  | PEquipment | 11.62 % | 10.82 % | 84.96 % | Drainage (0.9 %), Weathering (0.7 %), Rust (0.1 %) |
|  | JTape | 42.36 % | 22.53 % | 62.90 % | Weathering (8.7 %), EJoint (4.4 %), Rust (1.7 %) |
|  | WConccor | 95.87 % | 77.09 % | 68.60 % | Spalling (13.9 %), Weathering (6.1 %), Rockpocket (5.6 %) |
| DINOv2-L/14 + UPerNet (epoch 80) | **Crack** | 58.67 % | 40.58 % | 60.56 % | Weathering (10.0 %), Hollowareas (5.4 %), ACrack (4.1 %) |
|  | **ACrack** | 32.60 % | 21.70 % | 55.11 % | Weathering (10.3 %), Hollowareas (6.0 %), Crack (1.5 %) |
|  | Wetspot | 67.07 % | 38.80 % | 40.33 % | Weathering (36.0 %), Hollowareas (2.9 %), Rust (1.8 %) |
|  | **Efflorescence** | 48.87 % | 25.96 % | 67.51 % | Weathering (10.8 %), Hollowareas (1.8 %), Rust (1.6 %) |
|  | **Rust** | 40.20 % | 22.94 % | 58.94 % | Weathering (6.5 %), Spalling (3.0 %), Hollowareas (2.4 %) |
|  | Rockpocket | 78.98 % | 57.52 % | 39.88 % | Spalling (33.8 %), Hollowareas (17.3 %), Weathering (12.0 %) |
|  | Hollowareas | 22.26 % | 17.53 % | 72.10 % | Weathering (3.1 %), Spalling (1.8 %), Wetspot (0.9 %) |
|  | **Cavity** | 71.83 % | 37.64 % | 73.87 % | Weathering (9.7 %), Hollowareas (4.8 %), Wetspot (4.7 %) |
|  | **Spalling** | 40.08 % | 30.82 % | 67.79 % | Weathering (7.2 %), Hollowareas (2.9 %), Wetspot (1.2 %) |
|  | Graffiti | 28.97 % | 11.05 % | 80.53 % | Weathering (2.1 %), Hollowareas (1.1 %), ACrack (1.0 %) |
|  | Weathering | 46.30 % | 31.44 % | 82.49 % | Wetspot (1.3 %), ACrack (1.2 %), Hollowareas (1.2 %) |
|  | Restformwork | 50.46 % | 26.45 % | 57.05 % | Weathering (8.7 %), Spalling (6.0 %), Wetspot (2.4 %) |
|  | **ExposedRebars** | 29.06 % | 27.44 % | 10.35 % | Spalling (17.6 %), Rust (16.9 %), Hollowareas (5.6 %) |
|  | Bearing | 15.63 % | 8.68 % | 59.20 % | EJoint (3.8 %), Rust (2.2 %), Weathering (0.5 %) |
|  | EJoint | 15.25 % | 13.73 % | 76.46 % | JTape (1.4 %), Rust (0.9 %), Weathering (0.7 %) |
|  | Drainage | 16.19 % | 17.32 % | 87.45 % | Weathering (1.4 %), Rust (0.6 %), Wetspot (0.4 %) |
|  | PEquipment | 11.20 % | 11.14 % | 85.57 % | Drainage (0.9 %), Weathering (0.6 %), Rust (0.1 %) |
|  | JTape | 42.99 % | 22.44 % | 63.80 % | Weathering (8.6 %), EJoint (4.4 %), Rust (1.5 %) |
|  | WConccor | 96.17 % | 74.08 % | 68.70 % | Spalling (14.1 %), Weathering (5.8 %), Rockpocket (5.6 %) |
| SegFormer-B2 (best epoch) | **Crack** | 56.60 % | 50.87 % | 59.68 % | Weathering (11.8 %), Hollowareas (6.4 %), Spalling (3.3 %) |
|  | **ACrack** | 35.11 % | 21.30 % | 33.60 % | Weathering (14.2 %), Hollowareas (6.7 %), Wetspot (3.4 %) |
|  | Wetspot | 64.32 % | 56.40 % | 49.18 % | Weathering (28.8 %), Hollowareas (3.3 %), Rust (1.7 %) |
|  | **Efflorescence** | 52.80 % | 32.28 % | 65.08 % | Weathering (13.0 %), Wetspot (2.5 %), Hollowareas (2.1 %) |
|  | **Rust** | 43.35 % | 31.96 % | 61.54 % | Weathering (7.2 %), Spalling (4.2 %), Wetspot (2.8 %) |
|  | Rockpocket | 83.64 % | 68.37 % | 49.29 % | Spalling (32.1 %), Hollowareas (23.0 %), Weathering (8.2 %) |
|  | Hollowareas | 32.61 % | 26.62 % | 57.69 % | Weathering (8.7 %), Spalling (2.3 %), Wetspot (2.2 %) |
|  | **Cavity** | 73.20 % | 61.18 % | 71.10 % | Weathering (12.6 %), Wetspot (4.6 %), Hollowareas (3.8 %) |
|  | **Spalling** | 43.91 % | 34.45 % | 65.87 % | Weathering (8.7 %), Hollowareas (2.6 %), Wetspot (1.6 %) |
|  | Graffiti | 31.73 % | 12.77 % | 75.98 % | Weathering (3.9 %), Hollowareas (1.9 %), ACrack (1.1 %) |
|  | Weathering | 46.95 % | 37.54 % | 79.86 % | Hollowareas (1.9 %), Wetspot (1.7 %), Rust (1.4 %) |
|  | Restformwork | 56.04 % | 29.77 % | 54.77 % | Weathering (8.8 %), Spalling (7.8 %), Wetspot (5.0 %) |
|  | **ExposedRebars** | 41.81 % | 35.78 % | 12.93 % | Spalling (28.7 %), Rust (19.0 %), Hollowareas (12.6 %) |
|  | Bearing | 27.21 % | 14.86 % | 69.94 % | EJoint (5.2 %), Rust (2.2 %), Weathering (0.4 %) |
|  | EJoint | 28.11 % | 25.80 % | 75.59 % | Weathering (2.6 %), Rust (2.1 %), JTape (2.1 %) |
|  | Drainage | 27.78 % | 22.45 % | 78.10 % | Rust (3.4 %), Weathering (1.4 %), Wetspot (0.5 %) |
|  | PEquipment | 15.25 % | 17.56 % | 91.86 % | Weathering (0.8 %), Graffiti (0.2 %), Rust (0.2 %) |
|  | JTape | 51.65 % | 31.59 % | 57.05 % | Weathering (13.1 %), EJoint (5.1 %), Rust (3.0 %) |
|  | WConccor | 93.24 % | 55.97 % | 74.08 % | Spalling (12.1 %), Weathering (8.5 %), Efflorescence (4.4 %) |
| SegFormer-B2 (epoch 80) | **Crack** | 57.76 % | 50.02 % | 59.66 % | Weathering (11.9 %), Hollowareas (6.1 %), Spalling (3.6 %) |
|  | **ACrack** | 33.55 % | 25.40 % | 34.60 % | Weathering (13.4 %), Hollowareas (6.2 %), Cavity (3.4 %) |
|  | Wetspot | 65.20 % | 55.05 % | 47.58 % | Weathering (30.5 %), Hollowareas (3.1 %), Rust (1.6 %) |
|  | **Efflorescence** | 53.30 % | 31.77 % | 65.65 % | Weathering (13.2 %), Wetspot (2.2 %), Hollowareas (1.9 %) |
|  | **Rust** | 44.65 % | 30.26 % | 60.93 % | Weathering (7.8 %), Spalling (4.5 %), Wetspot (2.8 %) |
|  | Rockpocket | 83.50 % | 69.31 % | 47.91 % | Spalling (34.0 %), Hollowareas (22.8 %), Weathering (8.5 %) |
|  | Hollowareas | 34.79 % | 24.77 % | 57.68 % | Weathering (9.3 %), Spalling (2.6 %), Wetspot (1.9 %) |
|  | **Cavity** | 74.70 % | 60.09 % | 72.53 % | Weathering (13.0 %), Wetspot (4.2 %), Hollowareas (2.7 %) |
|  | **Spalling** | 43.07 % | 35.37 % | 65.31 % | Weathering (9.1 %), Hollowareas (2.4 %), Wetspot (1.5 %) |
|  | Graffiti | 31.90 % | 11.73 % | 78.07 % | Weathering (4.0 %), Hollowareas (1.2 %), ACrack (1.1 %) |
|  | Weathering | 46.33 % | 38.49 % | 80.56 % | Hollowareas (1.7 %), Wetspot (1.6 %), Rust (1.2 %) |
|  | Restformwork | 56.17 % | 28.31 % | 57.62 % | Weathering (8.6 %), Spalling (8.3 %), Wetspot (4.8 %) |
|  | **ExposedRebars** | 45.09 % | 33.46 % | 12.20 % | Spalling (31.9 %), Rust (21.1 %), Hollowareas (13.4 %) |
|  | Bearing | 27.47 % | 14.40 % | 75.34 % | EJoint (4.1 %), Rust (2.0 %), Weathering (0.2 %) |
|  | EJoint | 31.10 % | 22.43 % | 77.90 % | Weathering (2.6 %), Rust (2.3 %), JTape (2.0 %) |
|  | Drainage | 29.46 % | 21.32 % | 78.01 % | Rust (3.8 %), Weathering (1.5 %), Wetspot (0.5 %) |
|  | PEquipment | 16.15 % | 16.27 % | 92.37 % | Weathering (0.8 %), Graffiti (0.2 %), Rust (0.2 %) |
|  | JTape | 52.63 % | 29.66 % | 55.93 % | Weathering (14.9 %), EJoint (4.5 %), Rust (2.9 %) |
|  | WConccor | 94.05 % | 56.89 % | 74.10 % | Spalling (12.0 %), Weathering (9.3 %), Efflorescence (4.4 %) |
| U-Net R50 (best epoch) | **Crack** | 61.36 % | 49.42 % | 59.68 % | Weathering (11.2 %), ACrack (5.3 %), Hollowareas (4.2 %) |
|  | **ACrack** | 42.70 % | 36.76 % | 44.87 % | Weathering (12.1 %), Hollowareas (5.4 %), Cavity (5.3 %) |
|  | Wetspot | 67.33 % | 63.93 % | 46.83 % | Weathering (30.6 %), Hollowareas (1.6 %), Rust (1.5 %) |
|  | **Efflorescence** | 59.85 % | 34.75 % | 63.12 % | Weathering (16.9 %), Wetspot (3.5 %), Spalling (1.4 %) |
|  | **Rust** | 51.76 % | 32.51 % | 61.00 % | Weathering (9.6 %), Wetspot (3.4 %), Spalling (3.3 %) |
|  | Rockpocket | 81.37 % | 75.95 % | 50.80 % | Spalling (25.5 %), Hollowareas (16.4 %), Weathering (10.8 %) |
|  | Hollowareas | 43.78 % | 26.51 % | 56.89 % | Weathering (8.6 %), Spalling (4.1 %), Wetspot (2.8 %) |
|  | **Cavity** | 74.58 % | 72.23 % | 66.96 % | Weathering (14.3 %), Hollowareas (5.5 %), Wetspot (5.2 %) |
|  | **Spalling** | 51.65 % | 33.08 % | 65.92 % | Weathering (9.6 %), Hollowareas (2.8 %), Wetspot (2.4 %) |
|  | Graffiti | 37.89 % | 14.77 % | 72.14 % | Weathering (5.7 %), Hollowareas (1.7 %), Cavity (1.4 %) |
|  | Weathering | 49.73 % | 44.59 % | 80.60 % | Spalling (1.3 %), ACrack (1.2 %), Hollowareas (1.2 %) |
|  | Restformwork | 62.30 % | 31.35 % | 61.37 % | Weathering (10.1 %), Spalling (5.1 %), Wetspot (4.8 %) |
|  | **ExposedRebars** | 49.59 % | 33.21 % | 20.37 % | Spalling (28.7 %), Rust (20.1 %), Hollowareas (7.7 %) |
|  | Bearing | 40.86 % | 18.00 % | 72.62 % | EJoint (3.9 %), Rust (3.1 %), Weathering (2.9 %) |
|  | EJoint | 47.82 % | 38.16 % | 85.95 % | JTape (1.5 %), PEquipment (1.4 %), Rust (1.3 %) |
|  | Drainage | 49.55 % | 26.20 % | 81.13 % | Rust (4.0 %), Weathering (2.0 %), PEquipment (1.4 %) |
|  | PEquipment | 23.44 % | 18.47 % | 92.12 % | Weathering (1.1 %), Graffiti (0.2 %), Rust (0.2 %) |
|  | JTape | 61.17 % | 38.78 % | 63.28 % | Weathering (13.0 %), Wetspot (4.6 %), EJoint (3.4 %) |
|  | WConccor | 88.51 % | 86.50 % | 67.50 % | Spalling (11.6 %), Weathering (8.1 %), Cavity (5.4 %) |
| U-Net R50 (epoch 80) | **Crack** | 62.04 % | 48.49 % | 59.71 % | Weathering (11.8 %), ACrack (4.6 %), Hollowareas (4.5 %) |
|  | **ACrack** | 44.09 % | 34.10 % | 44.18 % | Weathering (13.7 %), Hollowareas (5.3 %), Cavity (5.2 %) |
|  | Wetspot | 69.76 % | 61.90 % | 45.62 % | Weathering (33.0 %), Hollowareas (1.8 %), Rust (1.5 %) |
|  | **Efflorescence** | 60.41 % | 33.66 % | 62.65 % | Weathering (17.7 %), Wetspot (2.7 %), Spalling (1.6 %) |
|  | **Rust** | 51.73 % | 31.36 % | 59.95 % | Weathering (10.4 %), Spalling (3.6 %), Wetspot (3.2 %) |
|  | Rockpocket | 80.04 % | 75.77 % | 50.36 % | Spalling (25.8 %), Hollowareas (16.4 %), Weathering (11.1 %) |
|  | Hollowareas | 43.88 % | 26.47 % | 56.45 % | Weathering (9.4 %), Spalling (4.2 %), Wetspot (2.6 %) |
|  | **Cavity** | 75.34 % | 70.89 % | 65.44 % | Weathering (16.3 %), Hollowareas (5.6 %), Wetspot (4.9 %) |
|  | **Spalling** | 50.11 % | 34.52 % | 64.44 % | Weathering (10.3 %), Hollowareas (2.9 %), Wetspot (2.0 %) |
|  | Graffiti | 38.28 % | 14.82 % | 72.18 % | Weathering (6.2 %), Hollowareas (1.7 %), Cavity (1.2 %) |
|  | Weathering | 48.06 % | 45.59 % | 81.91 % | Spalling (1.4 %), Hollowareas (1.1 %), Graffiti (1.0 %) |
|  | Restformwork | 62.75 % | 31.46 % | 61.18 % | Weathering (11.2 %), Spalling (6.1 %), Wetspot (4.5 %) |
|  | **ExposedRebars** | 50.41 % | 32.84 % | 20.05 % | Spalling (29.6 %), Rust (20.2 %), Hollowareas (8.1 %) |
|  | Bearing | 41.88 % | 16.94 % | 73.75 % | EJoint (3.5 %), Rust (3.3 %), Weathering (2.8 %) |
|  | EJoint | 50.43 % | 34.41 % | 85.14 % | PEquipment (1.7 %), JTape (1.6 %), Weathering (1.5 %) |
|  | Drainage | 49.99 % | 26.00 % | 81.38 % | Rust (4.2 %), Weathering (2.2 %), PEquipment (1.4 %) |
|  | PEquipment | 23.60 % | 18.43 % | 91.91 % | Weathering (1.3 %), Graffiti (0.2 %), Rust (0.2 %) |
|  | JTape | 62.89 % | 36.42 % | 62.09 % | Weathering (14.8 %), Wetspot (4.7 %), EJoint (3.1 %) |
|  | WConccor | 88.36 % | 86.57 % | 65.79 % | Spalling (12.4 %), Weathering (9.5 %), Cavity (5.3 %) |
| DeepLabV3+ R50 (best epoch) | **Crack** | 61.71 % | 50.55 % | 49.70 % | Weathering (16.3 %), Spalling (5.5 %), Hollowareas (5.0 %) |
|  | **ACrack** | 30.98 % | 36.73 % | 38.36 % | Weathering (9.3 %), Hollowareas (6.5 %), Wetspot (3.0 %) |
|  | Wetspot | 68.28 % | 62.95 % | 42.94 % | Weathering (33.8 %), Hollowareas (3.2 %), Rust (1.9 %) |
|  | **Efflorescence** | 59.87 % | 39.09 % | 61.08 % | Weathering (15.6 %), Wetspot (2.8 %), Spalling (2.7 %) |
|  | **Rust** | 54.16 % | 31.52 % | 56.16 % | Weathering (8.6 %), Spalling (4.3 %), PEquipment (3.4 %) |
|  | Rockpocket | 73.51 % | 67.95 % | 38.61 % | Spalling (28.3 %), Hollowareas (19.4 %), Weathering (10.5 %) |
|  | Hollowareas | 31.71 % | 29.19 % | 54.71 % | Weathering (8.7 %), Wetspot (2.8 %), Spalling (2.8 %) |
|  | **Cavity** | 57.52 % | 75.65 % | 61.03 % | Weathering (13.4 %), Hollowareas (8.7 %), Wetspot (6.4 %) |
|  | **Spalling** | 45.90 % | 42.39 % | 62.24 % | Weathering (9.5 %), Hollowareas (3.4 %), Wetspot (2.2 %) |
|  | Graffiti | 39.45 % | 13.23 % | 61.58 % | Weathering (7.9 %), Hollowareas (2.4 %), Cavity (1.3 %) |
|  | Weathering | 45.38 % | 42.95 % | 77.76 % | ACrack (1.8 %), Wetspot (1.8 %), Spalling (1.5 %) |
|  | Restformwork | 59.46 % | 35.63 % | 51.84 % | Weathering (13.1 %), Spalling (10.0 %), Wetspot (5.6 %) |
|  | **ExposedRebars** | 55.76 % | 35.37 % | 13.48 % | Spalling (35.6 %), Rust (27.3 %), Hollowareas (11.5 %) |
|  | Bearing | 23.15 % | 23.18 % | 70.24 % | EJoint (3.3 %), Rust (1.6 %), Weathering (1.0 %) |
|  | EJoint | 53.78 % | 25.43 % | 64.76 % | PEquipment (11.3 %), Weathering (3.6 %), JTape (1.8 %) |
|  | Drainage | 32.71 % | 28.08 % | 76.08 % | Rust (3.9 %), Weathering (2.0 %), PEquipment (0.6 %) |
|  | PEquipment | 15.85 % | 27.12 % | 88.97 % | Weathering (1.4 %), Drainage (0.2 %), JTape (0.1 %) |
|  | JTape | 59.32 % | 42.12 % | 54.62 % | Weathering (20.0 %), Rust (2.9 %), Wetspot (2.6 %) |
|  | WConccor | 83.40 % | 86.71 % | 55.94 % | Spalling (12.5 %), Cavity (8.1 %), Weathering (6.9 %) |
| DeepLabV3+ R50 (epoch 80) | **Crack** | 61.88 % | 49.54 % | 53.78 % | Weathering (16.1 %), ACrack (5.0 %), Spalling (4.4 %) |
|  | **ACrack** | 31.72 % | 38.92 % | 42.45 % | Weathering (6.9 %), Hollowareas (6.6 %), Wetspot (3.2 %) |
|  | Wetspot | 65.84 % | 57.81 % | 49.66 % | Weathering (28.8 %), Hollowareas (2.5 %), Rust (1.5 %) |
|  | **Efflorescence** | 59.46 % | 32.22 % | 68.31 % | Weathering (12.7 %), Wetspot (2.3 %), Spalling (2.1 %) |
|  | **Rust** | 52.40 % | 31.00 % | 61.61 % | Weathering (7.6 %), Spalling (3.7 %), PEquipment (2.7 %) |
|  | Rockpocket | 86.22 % | 64.65 % | 42.36 % | Spalling (34.7 %), Weathering (17.4 %), Hollowareas (12.5 %) |
|  | Hollowareas | 37.79 % | 23.42 % | 58.71 % | Weathering (8.4 %), Spalling (4.0 %), Wetspot (2.3 %) |
|  | **Cavity** | 67.75 % | 65.76 % | 65.43 % | Weathering (13.7 %), Hollowareas (6.0 %), ACrack (5.2 %) |
|  | **Spalling** | 47.28 % | 37.57 % | 66.94 % | Weathering (8.3 %), Hollowareas (2.8 %), Wetspot (2.4 %) |
|  | Graffiti | 39.05 % | 15.45 % | 78.99 % | Weathering (4.0 %), Hollowareas (1.4 %), ACrack (1.2 %) |
|  | Weathering | 49.92 % | 44.77 % | 80.42 % | Wetspot (2.2 %), Hollowareas (1.6 %), ACrack (1.5 %) |
|  | Restformwork | 63.66 % | 33.00 % | 53.87 % | Weathering (14.1 %), Spalling (9.0 %), Wetspot (6.7 %) |
|  | **ExposedRebars** | 49.69 % | 35.71 % | 17.28 % | Spalling (33.3 %), Rust (23.1 %), Hollowareas (12.5 %) |
|  | Bearing | 33.52 % | 14.71 % | 73.41 % | EJoint (4.7 %), Rust (2.4 %), Weathering (1.4 %) |
|  | EJoint | 48.57 % | 31.30 % | 83.12 % | PEquipment (3.3 %), Weathering (1.8 %), Rust (1.6 %) |
|  | Drainage | 39.60 % | 24.79 % | 83.83 % | Rust (4.4 %), Weathering (1.1 %), Wetspot (0.7 %) |
|  | PEquipment | 21.29 % | 19.69 % | 92.73 % | Weathering (1.1 %), Drainage (0.2 %), Graffiti (0.1 %) |
|  | JTape | 65.24 % | 35.48 % | 55.89 % | Weathering (21.6 %), Wetspot (3.8 %), Rust (2.9 %) |
|  | WConccor | 89.20 % | 80.62 % | 65.21 % | Spalling (11.4 %), Weathering (9.2 %), Efflorescence (6.1 %) |

## Files
- `threshold_summary.csv`, `threshold_per_class.csv`, `threshold_curves.csv` (IoU / precision / recall / F1 at every threshold 0.01-0.99), `fig_threshold`, `fig_precision_recall_per_class`.
- `size_detection.csv` (per class and size bin: label regions, detected strict / tolerant, mean coverage, region IoU, false-positive regions per 100 images),
  `fig_size_detection_7defects`, `fig_size_detection_19classes`.
- `crack_width_centreline.csv`, `crack_width_components.csv` (label cracks detected by median width), `fig_crack_width`.
- `errors_per_class.csv`: missed / false shares and the classes that missed pixels were predicted as.
- `metrics.json`: models, runs, checkpoints, epochs.
