# Head-turn diagnosis (synthetic geometry)

Average 3D face (MediaPipe canonical model) turned to exact angles; face ~220 px tall in a 640x480 frame. Slide = how far the nose tip moves in the aligned crop in one frame at 120 deg/s, 25 fps (the async swap pastes a face that is one frame old).

## yaw

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| +0 | -0.0 | 1.2% | 0 | 87% | 3.8 | 5.5 | 3.8 |
| +5 | +5.0 | 1.2% | 3 | 87% | 3.8 | 5.2 | 3.5 |
| +10 | +10.0 | 1.1% | 3 | 87% | 3.7 | 5.1 | 3.6 |
| +15 | +15.0 | 1.1% | 3 | 86% | 3.6 | 4.9 | 3.6 |
| +20 | +20.0 | 1.0% | 3 | 85% | 3.4 | 4.9 | 3.9 |
| +25 | +25.0 | 1.0% | 3 | 84% | 3.1 | 4.8 | 4.0 |
| +30 | +30.0 | 0.9% | 3 | 83% | 2.9 | 5.0 | 3.7 |
| +35 | +35.0 | 0.9% | 3 | 81% | 2.5 | 5.1 | 3.9 |
| +40 | +40.0 | 0.9% | 3 | 79% | 2.2 | 6.2 | 3.9 |
| +45 | +45.0 | 1.0% | 2 | 78% | 1.7 | 7.2 | 3.9 |
| +50 | +50.0 | 1.0% | 3 | 78% | 1.3 | 8.4 | 3.9 |
| +55 | +55.0 | 1.0% | 3 | 76% | 0.8 | 10.3 | 5.2 |
| +60 | +60.0 | 1.1% | 3 | 76% | 0.3 | 11.8 | 5.7 |
| +65 | +65.0 | 1.1% | 4 | 75% | 0.3 | 13.8 | 6.8 |
| +70 | +70.0 | 1.2% | 3 | 73% | 0.9 | 15.6 | 8.0 |
| +75 | +75.0 | 1.3% | 3 | 70% | 1.4 | 17.1 | 10.4 |
| +80 | +80.0 | 1.5% | 3 | 67% | 2.0 | 18.6 | 12.0 |

## pitch

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| -40 | -40.0 | 1.9% | 0 | 85% | 2.6 | - | - |
| -30 | -30.0 | 1.3% | 0 | 85% | 3.1 | - | - |
| -20 | -20.0 | 1.2% | 0 | 86% | 3.5 | - | - |
| -10 | -10.0 | 1.2% | 0 | 87% | 3.8 | - | - |
| +0 | -0.0 | 1.2% | 0 | 87% | 4.0 | - | - |
| +10 | +10.0 | 1.3% | 0 | 88% | 4.0 | - | - |
| +20 | +20.0 | 1.4% | 0 | 88% | 3.9 | - | - |
| +30 | +30.0 | 1.5% | 0 | 86% | 3.5 | - | - |
| +40 | +40.0 | 1.9% | 0 | 84% | 2.8 | - | - |

## roll

| angle | pose estimate | mask off the face | far-side overshoot (px) | visible face covered | slide per frame (px) | old-face mismatch | after catch-up |
|---|---|---|---|---|---|---|---|
| +0 | +0.0 | 1.2% | 0 | 87% | 0.0 | - | - |
| +10 | +10.0 | 1.3% | 0 | 87% | 0.0 | - | - |
| +20 | +20.0 | 1.2% | 0 | 87% | 0.0 | - | - |
| +30 | +30.0 | 1.2% | 0 | 87% | 0.0 | - | - |
| +40 | +40.0 | 1.2% | 0 | 87% | 0.0 | - | - |

