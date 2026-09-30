# Phi-WAM Experimental Results

This file collects the experimental results reported in the Phi-WAM manuscript. All values are
success rates in percent. RoboTwin evaluation is ongoing and is intentionally left as TODO.

## LIBERO Long

| Method | Success |
| --- | ---: |
| LAPA | 55.4 |
| UniVLA | 92.0 |
| pi0.5 | 92.4 |
| OpenVLA-OFT | 94.5 |
| Fast-WAM | 95.2 |
| VLA-JEPA | 95.8 |
| **Phi-WAM** | **96.5** |

## LIBERO-Plus Long

Zero-shot evaluation with matched third-person RGB observations after training only on LIBERO-10.

| Method | Camera | Robot | Language | Light | Background | Noise | Layout | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenVLA | 0.0 | 3.0 | 22.2 | 10.6 | 19.4 | 17.6 | 28.3 | 14.3 |
| OpenVLA-OFTw | 6.2 | 43.8 | 77.3 | 46.0 | 90.7 | 43.0 | 72.0 | 52.2 |
| NORA | 1.2 | 39.4 | 64.0 | 30.3 | 54.0 | 15.1 | 59.5 | 36.6 |
| WorldVLA | 0.0 | 12.2 | 20.6 | 20.4 | 1.7 | 1.6 | 4.4 | 8.2 |
| UniVLA | 1.9 | 53.2 | 64.2 | 65.7 | 74.4 | 25.4 | 16.4 | 39.9 |
| VLANeXt | - | - | - | - | - | - | - | 50.9 |
| **Phi-WAM** | **5.3** | 52.2 | **91.6** | **74.1** | **91.0** | 22.3 | **77.2** | **55.0** |

## Real-world Manipulation

Each task is evaluated over 30 trials.

| Method | Single-stage placement | Compositional placement | Drawer-bowl sequence | Average |
| --- | ---: | ---: | ---: | ---: |
| pi0.5 | 60.0 | 46.7 | 33.3 | 46.7 |
| Fast-WAM | 56.7 | 43.3 | 36.7 | 45.6 |
| VLA-JEPA | 66.7 | 60.0 | 40.0 | 55.6 |
| **Phi-WAM** | **83.3** | **76.7** | **66.7** | **75.6** |

## Ablation on LIBERO-Plus Long

| Variant | Success | Drop |
| --- | ---: | ---: |
| Reactive VLA (no future features) | 39.9 | -15.1 |
| Generic future features | 45.6 | -9.4 |
| Phi-WAM without calibration loss | 50.1 | -4.9 |
| **Phi-WAM** | **55.0** | - |

## RoboTwin 2.0

| Benchmark | Observation | Training scope | Result |
| --- | --- | --- | ---: |
| RoboTwin 2.0 clean tasks | Head + left wrist + right wrist RGB | Multi-task bimanual fine-tuning | **TODO** |

RoboTwin numbers will be added after the complete evaluation protocol has finished. Preliminary or
partial values are not reported as final results.
