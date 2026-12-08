# Models selected before test evaluation

All three augmented training pairs completed. Each of the six saved models
passed a reload check against all 4,529 PlantVillage validation images.
No new test evaluation has been run at the time this selection is recorded.

| Seed | Version | Epochs completed | Selected epoch | Validation accuracy |
| --- | --- | ---: | ---: | ---: |
| 551 | frozen | 10 | 10 | 96.40% |
| 551 | finetune | 9 | 6 | 98.68% |
| 552 | frozen | 10 | 10 | 96.18% |
| 552 | finetune | 10 | 9 | 99.05% |
| 553 | frozen | 10 | 9 | 96.18% |
| 553 | finetune | 10 | 8 | 98.83% |

These are validation scores, not final test findings. Every selected model will
be included in the fixed comparison; no seed is chosen using test performance.

The [selection record](selected-checkpoints.json) fixes all six checkpoint
fingerprints. The [training summary](training-summary.json) records settings,
learning histories, initialization fingerprints and validation measurements.
The recipe and budget remain those in the [plan](PLAN.md).
