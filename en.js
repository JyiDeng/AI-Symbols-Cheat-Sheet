const english = [
`Common abbreviations|MSE and MAE measure prediction errors. MLE estimates parameters. EMA smooths a sequence of values.
Mean squared error|Square each residual eᵢ and average over n samples. Large residuals contribute disproportionately.
Mean absolute error|Average the magnitudes of the n residuals. Each additional unit of deviation adds one unit to that sample’s loss.
Maximum likelihood estimation|For independent observations xᵢ, choose the parameter θ that maximizes the likelihood of the data.
Exponential moving average|Combine the current value xₜ with the previous average. A larger β gives more weight to past observations.`,
`Symbols & notation|Check how the paper defines each symbol. An overbar can denote a sample mean or a separate target encoder.
Estimates and predictions|Given input x, the model uses estimated parameters θ̂ to predict ŷ. A hat can also denote a unit vector.
Sample mean|If Eθ scores one example, the bar in this definition denotes the average score across n examples.
Target encoder|If a teacher uses θ̄ ← βθ̄ + (1−β)θ, the bar can denote the teacher encoder. It averages parameters before computing the output. Check the update rule.
Stop gradient|The forward pass returns x. Automatic differentiation blocks gradients along this path. For (a−sg(b))², a receives 2(a−b) and b receives zero from this term.
Perturbation and sampling|Above x, the tilde marks a sample perturbed by noise ε. Between x and p, it means that x follows distribution p.
Optimal solution|L is the objective. The minimum is a value, while arg min gives the set of parameters attaining it. A star marks one solution.
Gradient and partial derivatives|Component j gives the local rate of change of L as parameter j varies alone. The negative gradient gives steepest local descent in Euclidean space when nonzero.
Elementwise product|Multiplying corresponding entries of two column vectors gives a vector. Summing those products gives the scalar inner product.
Indicator function|Returns 1 when the true and predicted classes match and 0 otherwise. Its sample mean is accuracy.
Proportionality|The two sides differ by a positive factor independent of x. For discrete x, divide each weight by the sum of all weights to obtain probabilities.
Vector norm|For p ≥ 1, choosing 1 gives the sum of absolute values and choosing 2 gives Euclidean length. A superscript 2 squares the norm.`,
`Probability & statistics|Identify the random variables, the observed quantities and the parameters to estimate.
Joint probability|The comma in p(x, y) means “and”. Read ∣ as “given”. The event of interest goes on the left and the known conditions on the right.<br><br>Let A mean heavy traffic, B rain and C morning rush hour. Of 100 observations, 20 had rain and 12 of those had heavy traffic.<br><br>p(A, B) counts both events together, giving 12/100 = 12%. For p(A ∣ B), count only rainy observations, giving 12/20 = 60%. Thus 60% × 20% = 12%.<br><br>In p(A ∣ B, C), the comma separates two conditions. Among rainy morning rush hour observations, what fraction had heavy traffic?
Parameters|Here x is the observed input and θ is a model parameter. A semicolon separates them. Some authors use a comma instead.
Conditional probability|Among outcomes where B occurs, measure the fraction where A also occurs. B must have positive probability.
Bayes’ rule|Multiply the prior for θ by the likelihood of data D and divide by the marginal probability of D to get the posterior.
Maximum a posteriori|MAP adds a log prior to the MLE objective. A zero-mean isotropic Gaussian prior gives a squared norm penalty in the negative log objective.
Marginalization|Sum joint probabilities over all possible values of discrete Y. Use an integral for a continuous variable.
Expectation|For discrete x, weight each function value by its probability. The subscript gives the sampling distribution.
Variance and standard deviation|μ is the population mean. Standard deviation σ has the units of X. With independent identically distributed samples, divide the sum of squared deviations from the sample mean by n−1 for unbiased sample variance.
Standard error of the mean|s is the sample standard deviation of n independent identically distributed observations. Adjacent video frames can be correlated, so using the frame count may understate uncertainty.
Normal distribution|The second parameter here is variance. To draw a sample using standard normal noise ε, compute μ + σε using the standard deviation.
Conditional independence|Given Z, knowing Y does not change the conditional distribution of X. Zero correlation alone can coexist with nonlinear dependence.`,
`Normalization|Compare transformations of [2, 4, 6]. Check which axis supplies the statistics and what each transformation preserves.
Centering|Subtract the mean μ to get [−2, 0, 2]. Pairwise distances stay the same.
Standardization|Subtract the training mean and divide by the nonzero training standard deviation per feature. Using population statistics gives approximately [−1.225, 0, 1.225]. Reuse training statistics for validation.
Min-max scaling|Training minimum a and maximum b must satisfy b > a. The example becomes [0, 0.5, 1]. New values may fall outside this range.
Unit vector|For x = [2, 4, 6], compute 2² + 4² + 6² = 4 + 16 + 36 = 56. Divide each entry by √56 ≈ 7.483 to get approximately [0.267, 0.535, 0.802]. A small positive ε prevents division by zero. Inputs longer than ε yield unit length.
Whitening|Σ is the covariance matrix and I is the identity. Whitening decorrelates features. With invertible Σ and zero ε the resulting covariance is the identity.
Regularization|Add a penalty to loss L to discourage large weights w. The coefficient λ sets its strength.
Batch normalization|For convolutional features, compute each channel’s mean and variance across the batch and spatial positions. Learn scale γ and shift β. Inference typically uses running statistics.
Layer normalization|In a Transformer, compute mean μ and variance v over each token’s features. Index i selects a feature. γ and β scale and shift it. ε prevents division by zero.
RMS normalization|Average squared values across d features without centering. g is a learned scale and ε keeps the denominator positive.`,
`Loss functions|Each plot varies one quantity. Regression plots show one sample’s loss, typically averaged across a batch.
Squared loss|The residual e is prediction minus target. Doubling it quadruples the loss. Averaging gives MSE.
Absolute loss|The signed residual e has a loss with slope magnitude 1 away from zero. At zero the derivative is undefined and a subgradient of 0 is common.
Huber loss|e is the residual. With threshold δ = 1 the curve is quadratic near zero and linear for larger deviations.
Binary cross-entropy|y is a binary label and p the positive class probability. Here y = 1. Confident negative predictions incur a large loss.
Cross-entropy|k indexes classes, y is the target distribution and p the predicted distribution. With a one-hot target the plot varies the probability of the true class.
Focal loss|pₜ is the predicted probability of the true class. Here γ = 2 reduces the contribution of easy examples. Class weights are omitted.
Hinge loss|y is +1 or −1 and z is a classification score. The horizontal axis shows their product. Loss vanishes once it reaches 1.
Relative entropy|p is the target distribution and q its approximation. Both are Bernoulli here. The target probability is 0.7 and the plot varies q’s positive probability. Reversing the order usually changes the result.
Cosine loss|a and b are nonzero vectors. The plot varies their angle in radians. Aligned vectors have zero loss even if lengths differ.
Contrastive loss|s₊ is the positive similarity and sⱼ are negative similarities. The plot fixes one negative at 0 and temperature τ at 0.2.
Triplet loss|d₊ and d₋ measure distances from the anchor to a positive and a negative. With margin m = 1, loss vanishes when the negative is at least one unit farther away.
Dice loss|pᵢ is a foreground probability and yᵢ a binary label. The plot uses a single foreground pixel. Empty masks require an explicit convention.`,
`Activation functions|Move the pointer over a curve to read the input x and output. Softmax shows the first of two classes.
Rectified linear unit|Negative inputs give zero and positive inputs pass through unchanged. The entire negative half has zero gradient.
Leaky ReLU|α sets the negative slope, here 0.1. Gradients can pass through negative inputs.
Logistic function|e is the natural logarithm base. Zero maps to 0.5. The tails approach 0 and 1.
Hyperbolic tangent|e is the natural logarithm base. The output lies between −1 and 1 with slope 1 at the origin.
Gaussian error linear unit|Φ is the standard normal cumulative distribution function. An input of 1 gives about 0.841.
Sigmoid linear unit|σ is the sigmoid function. An input of −1 gives about −0.269.
Exponential linear unit|α controls negative saturation. Here α = 1, so the output approaches −1 for very negative inputs.
Smooth positive part|The logarithm is natural. The output is positive and its derivative is sigmoid. It can parameterize positive scales.
Class probabilities|z contains raw scores. Index i selects one class and j ranges over all classes. With scores (x, 0), the first probability equals sigmoid(x).
Smooth nonmonotonic activation|tanh is the hyperbolic tangent applied to Softplus. For very negative inputs the output approaches zero from below.`,
`Model training|Follow an image from input patches to feature vectors and examine how the optimizer updates the model.
Image patches|Divide an H by W image into nonoverlapping squares of side P. Assuming exact divisibility, a 224 by 224 image with 14 by 14 patches gives 256 image tokens. Count special tokens separately.
Scaled dot-product attention|Q contains queries and K contains keys, each with dₖ features. Row-wise softmax converts scores into weights for a weighted sum of rows of V.
Linear probe|Freeze encoder f and train only matrix W and bias b. High held-out accuracy indicates linear access to the target. Testing whether the original model uses it requires interventions.
Stochastic gradient descent|gₜ is the current minibatch gradient of the loss. Learning rate η scales the step opposite the gradient.
First and second moments|m smooths gradients and v smooths their elementwise squares. Each β controls past weight. After bias correction Adam divides the first moment by the square root of the second plus a small constant.`,
`Evaluation metrics|TP and TN count correctly classified positives and negatives. FP counts false alarms and FN counts misses. Check for zero denominators.
Intersection over union|A is the predicted region and B the annotated region. Bars denote area. Intersection 30 and union 50 give 0.6. Define a convention for empty unions.
Precision and recall|Of 10 detections, 8 are correct. With 4 more missed positives, precision is 80% and recall is about 67%.
Harmonic mean|P is precision and R is recall. A low value of either pulls F1 down. A common convention gives zero when both are zero.
Coefficient of determination|Compare squared residuals with those of predicting the evaluation set mean. A negative score means larger total squared error. Constant targets give a zero denominator.
Accuracy|The fraction of correct predictions. With one positive in 100 samples, always predicting negative gives 99% accuracy and zero recall.
Specificity|The fraction of actual negatives correctly rejected. Three false alarms among 100 negatives give 97% specificity.
False positive rate|The fraction of actual negatives labeled positive. The denominator includes all actual negatives.
Balanced accuracy|Average the recall of the two classes. Both classes get equal weight even if positives make up only 1% of samples.
Area under the ROC curve|Sweep the threshold. The horizontal axis u is the false positive rate and the vertical axis is recall. Random rankings have expected area 0.5.
Average precision|Add predictions in descending score order. Weight precision P by each increase in recall R. Detection benchmarks often use interpolated precision.
Mean average precision|Average AP over C classes. Specify the IoU threshold. AP50 uses 0.50 and the main COCO metric averages over ten thresholds from 0.50 to 0.95.
Dice coefficient|A is the predicted region and B the reference. Intersection 30 and combined areas 80 give 0.75. Define how to score two empty masks.
Mean IoU|Average class IoUs across C classes. Check whether background and absent classes are included.
Root mean squared error|Square the n prediction residuals, average them and take the square root. For pixel coordinates the result is in pixels.
Mean absolute percentage error|Scale each absolute deviation by the target magnitude. Zero targets make the ratio undefined. Near-zero targets can produce large percentages.
Average displacement error|Average Euclidean distances between predicted and true positions over T future frames. Distances of 1, 2 and 6 pixels give ADE of 3 pixels.
Final displacement error|Measure distance between predicted and true positions at the last frame only. Distances of 1, 2 and 6 pixels give FDE of 6 pixels.
Peak signal-to-noise ratio|L is the maximum pixel value, usually 255 for 8-bit images. MSE measures mean squared pixel error. Halving it increases PSNR by about 3.01 dB.`
]
const translated=english.map((block,i)=>{
 const [[title,desc],...items]=block.split('\n').map(line=>line.split('|'))
 if(items.length!==chapters[i].items.length)throw Error(title)
 return {title,desc,items:items.map(([t,d],j)=>{
 const [k,,f,,alias,key]=chapters[i].items[j]
 return [k,t,f,d,alias,key]
 })}
})
