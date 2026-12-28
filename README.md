Great result: cost fell from 100,000 to 12,090, about 88% lower.

Outcome	Trucks	Cost
Failures caught	183 of 200	0
Failures missed	17	8,500
False alarms	359	3,590


- The best threshold depends on the cost of each mistake, not on 0.5.
- If the best value is near the edge of a search range, widen the search.
- Model scores are not always true probabilities.

- Compare ranking quality (PR-AUC) separately from the decision threshold.
- A very small score difference doesn't prove one model is better.
- Threshold tuning cut validation cost from 15,810 to 6,470.
- Parameters are learned by the model; hyperparameters are chosen before training.
- Optuna searches hyperparameters using the results of earlier trials.
- Tune on training data with cross-validation, not on the test set.
- Each model needs its own threshold, because their scores are on different scales.
- argmin gives the position of the lowest value; min gives the value itself.
- An objective function takes a trial and returns the score to optimise.
- A study runs many trials and remembers the best one.
- Cross-validation makes a setting's score less dependent on one lucky split.

- Better PR-AUC in tuning doesn't guarantee lower cost.
- Report results honestly, even when tuning doesn't help.
- Choose the model with cross-validation, and keep the test set for one final check.

- Wrapping repeated steps in a function keeps comparisons fair and code short.

- The test set is used once, for the final unbiased check.
- Save the model and its threshold together.

"Cut estimated maintenance cost by 94% against a no-inspection baseline, catching 95% of APS failures on unseen test data."

- A demo should work without the visitor preparing any data.
- A hand-picked demo sample shows behaviour, not performance.

- An image is the packaged recipe; a container is a running copy of it.
- Pinned versions make a saved model load reliably elsewhere.
- Two programs can't listen on the same port; map the container to a different one.












