# Deep Neural Networks Homework 1: Multitask Learning for Geometric Shape Classification and Counting

Piotr Dąda

All the code can be found in the main `.ipynb` file or on Google Colab (https://colab.research.google.com/drive/1QDcyrEZHR-epQiWRUZ5p8prCELptrMA_?usp=sharing). The details of the task can be found in the separate `task_details.ipynb` file.

## Exploratory data analysis

The first and most important thing to do when working with images it visualising them, so despite the task asking for only 3 plots / tables I decided the first plot I make will simply show a grid of images with their labels.

I also checked if all the rows in the labels file sum up to 10, and confirmed that they do as a little sanity check.

![grid_of_images](grid_of_images.png) Grid of first 12 images.

This makes it clear that the problem is not very easy: the images are difficult to label for a human. It looks like the shapes were placed by choosing pixels corresponding to a particular shape and inverting their color. It also looks like there is a little bit of noise present, which might be a result of multiple shapes overlapping.

The next 2 plots I made are histograms different class distributions (the actual classes and the other are one of 1&9, 2&8, 3&7, 4&6, 5&5). Those 2 plots might be important because missing classes in training data would make it imossible to achieve good results and might help make some decisions about the model. Also, an image with just 1 shape of a certain type could be very difficult to classify properly.

![class_dist](class_distribution.png)

![split_dist](split_dist.png)

Turns out that the distributions of the entire dataset and the training set (first 9000 images) look very similar. There are no 'hard' images with just one shape of a certain kind in the entire dataset. There are also about 2 times less images in the 5&5 class than the other classes on the second histogram, which once again tells us a little about how the images were generated.

## Model architecture

The model `ShapeNet()` is designed according to the requirements. There are 3 parts.:
- The backbone: this part is copy pasted from the task as requested and the biggest hindrance in the model's performance as it does not contain any pooling layers and is quite large. It flattens the output of the convolutions and contains a linear layer, so there is no reason to use convolutions at this point as the spatial information is already lost and the heads' job is to extract what the backbone managed to encode.

- The classification head (`head_cls`). This is the larger one because there is a requirement for the 2-head experiment to reach 50% accuracy, which is mostly the job of this head. I wanted to make sure that the information about the classes is extracted properly as it may be a little complicated (due to how the images look). I didn't test a smaller classification head though, so it may not be necessary to have this many layers. The head looks like this (with some justifications):
```
    1. nn.Linear(256, 256), # matching the backbone
    nn.BatchNorm1d(256), # Adding batch norms improved accuracy
    nn.ReLU(), # Reusing the same activation as in the backbone

    2. nn.Linear(256, 256), # Repeated part to add depth
    nn.BatchNorm1d(256),
    nn.ReLU(),

    3. nn.Dropout(0.2),    # Arbitrary choice to use dropout

    4. nn.Linear(256, 135), # Output needs 135 classes as specified on Slack
    nn.LogSoftmax(dim = 1) # As required to return log_probs
```

- The regression head (`head_cnt`). It's more shallow because there was no requirements for the regression head. It looks like this:
```
    1. nn.Linear(256, 128), # Once again matching the backbone
    nn.BatchNorm1d(128), # Smaller size because we need to go down to 6 anyway
    nn.ReLU(),
    
    2. nn.Dropout(0.2), # An arbitrary choice again

    3. nn.Linear(128, 6) # Regressing number of 6 types of shapes
```

The models feeds the data into the backbone and then the output of the backbone into both heads. Their outputs are returned. The loss is calculated in the `ShapeTrainer()` class as:
$$ Loss = \lambda_{\text{cls}} \cdot \text{NLLLoss(classification)} + \lambda_{\text{cnt}} \cdot \text{SmoothL1Loss(regression)}
$$
I added the extra parameter to make it easy to run the model that ignores one or the other head, both lambdas are equal to 1 by default.

While training the model for the first time (before augmentations) the accuracy kept jumping up and down and I couldn't get it to the desired 50%. I hypothesised it might be because of the learning rate being too big and therefore decided to use a scheduler to lower it when the accuracy doesn't get better for a while (for 3 epochs). It helped the pre-augmentations model jump from inconsistent ~20% accuracy to consistent ~30% accuracy so I kept it there. It does not modify the requested optimizer.

## Augmentations

The `ShapeDataset()` class handles the augmentations with the parameter (only for the training set). It might be worth mentioning that I didn't assign proper labels to all 135 classes, the dataset handles it by calculating a mapping from the 6D label to one of the classes and uses it to handle the labels. Out of the 6 suggested augmentations I decided it would be the best to implement the flips and rotation because the other augmentations seem to be bad ideas to me and using those 3 allows for a nice implementation: applying each transformation to an image with probability 50% results in assigning a 12.5% probability of using any transformation of the $D_4$ dihedral group, and because all those transformations are like completely new images for the model, it is practically equivalent to expanding the training data by a factor of 8. As for the other 3 augmentations:
- changing brightness / contrast does not have any effect on the actual shapes on the images but would allow the model to generalise better to new images with different brightness / contrast,
- adding noise might make the model more immune to noisy images but the noise present on our dataset is not very significant, the shapes are mostly clear unless a lot of them are in a single spot,
- random erasing might obscure some small shapes enough to mislead the model.

The augmentations are applied randomly in every epoch.

## Experiments

I should mention that I visualised the confusion matrices and calculated the F1 scores in a separate `f1_and_cf()` function because the `test()` function was becoming a bit too cluttered and I struggled to read it myself. It could be done inside it, but I chose to prioritise having at least a little readability in the code.

I didn't calculate the per-pair and per class statistics because I would probably fail to deliver the project on time if I did that. Also, the confusion matrices only have 105 classes because the other 30 never appear in the labels (as discussed earlier) and the model never classifies the image as one of them. If the confusion matrix was expanded to 135 classes it would just be completely white on that part.

### Experiment 1: both classification and regression heads

I focused on this experiment first because it is the one with the accuracy threshold. I chose $\lambda_{cnt} = 0.1$ to somehow express my desire for the model to prioritise the accuracy and because the counts of shapes on each image sum to 10, but it is a somewhat arbitrary choice. Of course $\lambda_{cls} = 1.0$.

![exp1](experiment1.png) Per epoch metrics of the first experiment.

![cf1](cf1.png) Confusion matrix for the first experiment.

### Exeriment 2: classification loss only

That means $\lambda_{cls} = 1.0$ and $\lambda_{cnt} = 0.0$.

![exp1](experiment2.png) Per epoch metrics of the second experiment.

![cf2](cf2.png) Confusion matrix for the second experiment.

### Experiment 3: Regression loss only

That means $\lambda_{cls} = 0.0$ and $\lambda_{cnt} = 1.0$. Here, the model expectedly ignored the accuracy so it didn't stop early. Early stopping based on for example RMSE could be used but I didn't want to arbitrarily pick a value to use for the stopping criterion so I decided to just train the model for 30 epochs and see how it performs.

![exp3](experiment3.png) Per epoch metrics of the third experiment.

![cf3](cf3.png) Confusion matrix for the third experiment.

## Results

Each experiment is identified by the lambda values associated with it. The following table compares the results of the 3 experiments

| $\lambda_{cnt}$ | $\lambda_{cls}$ | RMSE | MAE | F1 | ACCURACY | EARLY STOP | EPOCHS |
|---|---|---|---|---|---|---|---|
|  0.1 | 1.0  |  0.6845 |  0.4213 | 0.4917  | 51.20%  | YES | 22 |
|  0.0 |  1.0 | 3.0909  |  1.8423 | 0.4784  |  50.50% | YES | 25 |
| 1.0  | 0.0  |  0.6222 |  0.3780 |  0.0000 |  0.00% | NO | 30 |

The most obvious interpretation of those results is that the 2-headed model is about as good at classification as the classification-only model and about as good at regression as the regression-only model while all 3 have a similar number of parameters (because the backbone is unnecessarily large). It is very important to clearly define an appropriate way of measuring a particular model's performance.

One conclusion that comes to mind here is that regardless of the interpretation of this task (regression vs classification) the model is at its core still solving the same problem, which is finding shapes, or rather patterns, in an image. So the 2 heads are just 2 slightly different ways of drawing out the information about a particular image.