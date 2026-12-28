# Fault Diagnosis on the Tennessee Eastman Process: Robustness to Sensor Noise

A small learning project on classifying faults in a simulated chemical plant from sensor readings, and checking how quickly accuracy drops when the sensors become noisy. It is inspired by research on fault detection and diagnosis, including Prof. Raghunathan Rengaswamy's work at IIT Madras. It is a **simplified toy study**, not a reproduction of any paper.

## Data
The Tennessee Eastman Process (TEP) is a standard simulated benchmark for fault diagnosis. I used the `python_data_1year.csv` file from the public repository `anasouzac/new_tep_datasets` (Souza et al.), which has 175,200 samples taken every 3 minutes. Each sample has 41 measurement variables (XMEAS) and 11 manipulated variables (XMV). The `STATUS` column is the label: I treated 0 as normal operation and 1 to 20 as fault types.

## What I did
- Split the data **by time**: the first 70% for training and the last 30% for testing. A random shuffle would put nearly identical neighbouring samples in both sets and inflate the accuracy.
- Trained on every 3rd training row (40,880 rows) to keep the run fast.
- Trained two models on clean data: a Random Forest (100 trees) and a small neural network (one hidden layer of 64 units, with feature scaling).
- Added Gaussian noise to the **test** sensor readings only, with a standard deviation of 0, 0.1, 0.25 or 0.5 times each sensor's training standard deviation, and measured accuracy and macro F1.
- One run per setting, with a single random seed.

## Results
<img width="1089" height="390" alt="image" src="https://github.com/user-attachments/assets/cdb69567-91ab-4f29-bd43-2d46dedd72ef" />


| Noise | Random Forest accuracy | Neural Net accuracy | RF macro F1 | NN macro F1 |
|---|---|---|---|---|
| 0 | 0.752 | 0.765 | 0.588 | 0.597 |
| 0.1 | 0.742 | 0.746 | 0.583 | 0.589 |
| 0.25 | 0.618 | 0.551 | 0.533 | 0.523 |
| 0.5 | 0.438 | 0.312 | 0.439 | 0.395 |

- Both models reached about 75 to 77% accuracy on clean test data. For comparison, always guessing the most common label (normal) would give 47.8%. This is a hard problem, so neither model gets close to perfect.
- Small noise (0.1) barely hurt either model. Accuracy dropped sharply at noise 0.25 and above.
- The neural network was slightly ahead on clean data, but the Random Forest held up better as noise grew. At noise 0.5, the Random Forest reached 0.438 accuracy against 0.312 for the neural network.
- At noise 0.5, **both models fell below the 47.8% guess-normal baseline**, so at that level they were doing worse than always predicting normal.
- Macro F1 is computed only over the 18 labels that appear in the test set, and is not directly comparable with the baseline accuracy.

## Limitations
- Faults 8, 17 and 19 never appear in the test period, because of the time-ordered split, so no model is evaluated on them.
- Only one random seed and one run per setting, so the differences between models are indicative, not conclusive. The clean-data gap (0.765 vs 0.752) is too small to call.
- The neural network printed a convergence warning (it hit the 50-iteration limit), so it is probably under-trained.
- Models were trained on clean data and tested on noisy data. I did not try training with noise.
- No hyperparameter tuning, and no use of temporal context (each row was classified on its own).
- Simulated data from a public repository, not a real plant.

## How to run
Open the notebook in Google Colab and run all cells. It downloads the data from GitHub and needs numpy, pandas, matplotlib and scikit-learn. Runtime is a few minutes.
