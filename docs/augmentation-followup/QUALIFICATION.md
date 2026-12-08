# Checks before full augmented training

The original baseline can be reused. No full baseline rerun is needed for this
comparison. The machine, recorded Python/PyTorch/torchvision versions, pretrained
weights, categories, image lists and model architecture match. All six original
checkpoint fingerprints match their published selection record. The original GPU
driver version was not recorded, so we cannot claim complete environment identity.

The unchanged no-augmentation path was checked against the original saved
feasibility trial: both frozen and fine-tuned runs reproduced every training and
validation metric exactly for both epochs, including initialization and final
feature fingerprints. The selected trial image lists matched. This is a short
reproduction check, not a claim that every full rerun must be bitwise identical.

Original and current preprocessing also produced identical tensors for 50 actual
PlantVillage validation images. Code inspection found unchanged optimizer,
learning rates, batch size, feature model, early stopping and checkpoint selection.
New code adds optional training transforms and explicit experiment metadata.

## Augmentation works and remains limited to training

All 11 existing optional-experiment tests passed, including deterministic behavior
without augmentation, recorded settings, repeatable seeded augmentation with zero
and multiple workers, and separation of training/validation/test populations.

The augmented GPU trial completed both modes for two epochs on 704 training and
176 validation images. Paired warmup results matched. Frozen features and
batch-normalization running statistics remained fixed; fine-tuned features changed.
These small trial scores are not findings about generalization.

Six fixed training examples were inspected as originals plus three augmented
views each. Tensor checks confirmed that training inputs change, the same seed
repeats those changes, and unaugmented inputs remain deterministic. The preview
shows flips, modest rotations, crops and color variation. Some leaf edges are
cropped, including the small leaf example; visible texture remains, but this is
not expert assurance that every transformed photo retains all disease clues.
This risk belongs in the interpretation of the combined recipe.

The image-bearing preview stays in ignored local storage:
`outputs/experiments/augmentation-2026-12-08/augmentation-training-preview.png`.
Machine-readable checks are in [qualification.json](qualification.json).

## Resource check and one aborted qualification trial

The first no-augmentation qualification attempt was stopped by the initial
3 GiB summed-RSS guard after one epoch. It did not complete and is not counted as
a successful run. RSS counts shared loader pages repeatedly. The corrected
supervisor measures proportional memory (PSS) as well, with a 2.5 GiB PSS limit,
6 GiB summed-RSS ceiling, a 600 MiB available-memory floor, and 45-minute wall
limit per command. The successful retry used identical scientific settings.

The successful baseline trial peaked at 1,581 MiB proportional process memory;
the augmented trial at 1,614 MiB. Both exited successfully. Full runs will use
one GPU job at a time and the same limits. Raw logs, process IDs, timings and
exit records remain under the experiment's ignored `logs/` folder.
