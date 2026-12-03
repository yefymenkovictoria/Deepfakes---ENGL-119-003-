# Head-turn diagnosis (synthetic geometry)

Average 3D face (MediaPipe canonical model) turned to exact angles; face ~220 px tall in a 640x480 frame. Slide = how far the nose tip moves in the aligned crop in one frame at 120 deg/s, 25 fps (the async swap pastes a face that is one frame old).

## yaw

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| +0 | -0.0 | 0.8% | 0 | 89% | 3.8 | 5.5 | 3.8 |
| +5 | +5.0 | 0.9% | 0 | 89% | 3.8 | 5.2 | 3.5 |
| +10 | +10.0 | 0.9% | 0 | 88% | 3.7 | 5.1 | 3.6 |
| +15 | +15.0 | 1.1% | 0 | 88% | 3.6 | 4.9 | 3.6 |
| +20 | +20.0 | 1.2% | 0 | 87% | 3.4 | 4.9 | 3.9 |
| +25 | +25.0 | 1.2% | 0 | 85% | 3.1 | 4.8 | 4.0 |
| +30 | +30.0 | 1.4% | 0 | 85% | 2.9 | 5.0 | 3.7 |
| +35 | +35.0 | 1.5% | 0 | 84% | 2.5 | 5.1 | 3.9 |
| +40 | +40.0 | 1.7% | 0 | 83% | 2.2 | 6.2 | 3.9 |
| +45 | +45.0 | 1.3% | 0 | 79% | 1.7 | 7.2 | 3.9 |
| +50 | +50.0 | 1.6% | 0 | 78% | 1.3 | 8.4 | 3.9 |
| +55 | +55.0 | 1.7% | 0 | 77% | 0.8 | 10.3 | 5.2 |
| +60 | +60.0 | 1.9% | 0 | 75% | 0.3 | 11.8 | 5.7 |
| +65 | +65.0 | 2.0% | 0 | 74% | 0.3 | 13.8 | 6.8 |
| +70 | +70.0 | 2.2% | 0 | 73% | 0.9 | 15.6 | 8.0 |
| +75 | +75.0 | 2.4% | 0 | 71% | 1.4 | 17.1 | 10.4 |
| +80 | +80.0 | 2.8% | 0 | 68% | 2.0 | 18.6 | 12.0 |

## pitch

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| -40 | -40.0 | 1.1% | 0 | 87% | 2.6 | - | - |
| -30 | -30.0 | 1.0% | 0 | 88% | 3.1 | - | - |
| -20 | -20.0 | 0.9% | 0 | 88% | 3.5 | - | - |
| -10 | -10.0 | 0.9% | 0 | 88% | 3.8 | - | - |
| +0 | -0.0 | 0.8% | 0 | 89% | 4.0 | - | - |
| +10 | +10.0 | 0.9% | 0 | 89% | 4.0 | - | - |
| +20 | +20.0 | 0.9% | 0 | 89% | 3.9 | - | - |
| +30 | +30.0 | 1.0% | 0 | 87% | 3.5 | - | - |
| +40 | +40.0 | 1.1% | 0 | 83% | 2.8 | - | - |

## roll

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| +0 | +0.0 | 0.8% | 0 | 89% | 0.0 | - | - |
| +10 | +10.0 | 0.9% | 0 | 89% | 0.0 | - | - |
| +20 | +20.0 | 0.8% | 0 | 89% | 0.0 | - | - |
| +30 | +30.0 | 0.9% | 0 | 89% | 0.0 | - | - |
| +40 | +40.0 | 0.8% | 0 | 89% | 0.0 | - | - |

## mask: before vs after head-turn step 3

Leak = share of the mask's weight that falls OFF the visible face (lower is better). 'Far-side error' moves the far side's outline points 4% of the face width outwards.

| yaw | leak before | leak after | leak before, far-side error | leak after, far-side error | face covered before | face covered after |
|---|---|---|---|---|---|---|
| 0 | 1.2% | 0.8% | 1.2% | 0.8% | 87% | 89% |
| 10 | 1.1% | 0.9% | 2.8% | 2.3% | 87% | 88% |
| 20 | 1.0% | 1.2% | 2.6% | 2.4% | 85% | 87% |
| 30 | 0.9% | 1.4% | 2.5% | 2.2% | 83% | 85% |
| 40 | 0.9% | 1.7% | 2.5% | 1.9% | 79% | 83% |
| 50 | 1.0% | 1.6% | 2.7% | 2.0% | 78% | 78% |
| 60 | 1.1% | 1.9% | 3.2% | 2.4% | 76% | 75% |
| 70 | 1.2% | 2.2% | 3.3% | 2.6% | 73% | 73% |
| 80 | 1.5% | 2.8% | 3.9% | 3.2% | 67% | 68% |

