# TechTrack Case Study
### What are we solving?
Object detection has historically been performed by humans manually using their senses, but our societal push towards automation grants us more powerful and efficient avenues of detection. The goal of this programmatic composition is to save work hours safely through the creation of a warehouse robotic perceptor. Whether it be finding insights into worker-shipment interactions or being vigilant about safety hazards, an automated object detection system would no-doubt be helpful.
### Who consumes the output?
In a broad system design, this output would ideally be consumed by human decision makers or analysts. Analysts can decompose collected metrics to better-understand worker patterns and efficiencies; this can be used by leadership to implement change beneficial to the workforce. On the general human decision-maker side, a human designated as monitor can consume automated detections of safety hazards. For example, the system could output a detection for smoke, and after a human is alerted, the human acts decisively on the information.
### What failures matter the most?
False negatives absolutely matter the most. In a warehouse environment, there are countless people either passing through or working within. A critical concern is the safety of all in the warehouse. As such, object detection in this context is a no-fail job. To have a false negative for, say, a fire or perhaps a speeding vehicle would endanger human life, and is unacceptable. 
### What constraints exist?
We are limited primarily by two factors: compute and timing. Our compute for this system is limited in that it is designed with standard commercial CPUs in mind; we are not designing with GPUs in mind. Because of this, our object-detection model is a lightweight version of YOLO: YOLO tiny. We are also limited by the real-time nature of the problem; our system must respond quickly to threats in real-time if they arise. 

## Task 1: Model Performance Comparison (Model Selection)
### Which model do we choose to keep our people safe?
Using the contents of logistics.zip, model1 and model2 were compared. Mean average precision (mAP) was used as the metric for class performance.



![yolo](image-1.png)

    TABLE 1: YOLOv4Tiny Model Comparison Metrics; Model 2 Advantage

Table 1 demonstrates that overall, model 2 has a non-negligible performance advantage over model 1; the mAP advantage is approximately 0.06 stronger than model 1's mAP. 

Highlighted in red are classes where model 2 performs at least ~8% better than model 1. There are 9 occurrences of these overperformances from model 2. Unhighlighted classes are classes where model 2 outperformed model 1, but not by a sizable amount.

Model 1, highlighted in blue, did not have any significant advantages over model 2; most of its overperformances were either roughly on-par with model 2 OR approximately 1% better. There are 3 instances where model 1 met or barely exceeded model 2's performance. Model 1 consistently performs weaker than model 2. 

In terms of system design, the preferable option based on Table 1's findings is a clear victory for model 2; this model should be chosen over model 1 for further refinement in any model-detection pipeline. Of note, there are quite a few classes that could pose a threat, but the greatest threat to the most people would potentially be a fire; the fact that model 2 is significantly better than model 1 at detecting smoke is a critical advantage for safeguarding lives.
## Task 2: Dataset Sampling Strategy (Dataset Sampling)
### How do we pick representative training samples that minimize safety risk?
As mentioned previously, worker safety in this dynamic enviroment is a no-fail, paramount job. We've established from task (1) that model 2 has the best potential. Model 2, while a strong contender to put through the pipeline, falls too short for critical safety indicators; Table (1) from task (1) reminds us that smoke achieved average precision (AP) of ~0.38 and fire lagged at ~0.22 AP. In the event of a dangerous event, our system is not currently very reliable; we would want to improve our recall. We can do this by improving the AP of each class, affording us more favorable positions on our precision-recall curves. Since the cost of a false negative is catastrophic, improving our precision-recall curves towards recall, at the expense of precision, for these dangerous classes would allow us to catch more fires, even though we'd be catching more false alarms.




![alt text](image-2.png)

    TABLE 2: Custom Dataset Class Distributions; Oversample on Critical Classes
In red are visible the most critical of detections; these can result in severe injury or death at scale. To emphasize their importance to our model, we give them substantial preference in their percentage of our dataset. This selection is likely to result in increased AP (and better recall) for these classes. 

The yellow classes are also important safety indicators / objects, but are unfortunately underrepresented generally with low relative frequencies in the dataset. To oversample them, the custom sample incorporates *all* instances as in the case of the red classes.
## Task 3: Threshold Design (Parameter Configuration)
### What parameter configuration maximizes our selected model's performance?
In optimizing our model's performance, we want to encourage the model away from duplicate detections for the same object. For our non-maximum suppression, the score threshold was left static at 0.5. The focus on parameter config was to find an optimum IoU threshold that maximizes mAP. 

![alt text](image-3.png)
    
    TABLE 3: Searching Multiple IoUs; highest mAP noted.
Search was conducted on the full dataset with caching to accelerate the process. The whole dataset was used as opposed to the subset from task (2) with the belief that mAP will stay consistent later on a sample representative of that same dataset.

We see that the highest mAP from a grid search occurs at an IoU of 0.88. This means NMS does not suppress overlapping boxes of objects as aggressively as lower IoU thresholds. This may indicate that the dataset it draws from contains images that have multiple objects that are in close proximity, crowding each other. The decreased suppression indicates that higher recall results as a result of a more liberal suppression process. Of course, if deployed in a real-time environment, this has the potential to flag more objects in a frame than there actually exist. The detection threshold does not change, but the number of detections may change. This is a tradeoff for the ability to better identify how many distinct objects may be in a frame. Depending on the needs of the warehouse, the threshold can be tweaked. My recommendation is to allow a higher IoU to improve recall and suppress fewer distinct objects.
## Task 4: Augmentation Impact (Robustness Analysis)
### How well can our model perform under suboptimal or adversarial conditions?
We pivot to using our subset of data to see how model 2 performs under augmentation. It may be the case that during the training cycle, suboptimal data finds its way into the pipeline somehow and degrades performance. Or perhaps, data not representative of the population is trained on. Further still, perhaps the percept in the warehouse (camera) begins to malfunction or degrade in equipment. Whatever the case, it would behoove us to see the effect nonstandard inference inputs have on our performance.

![alt text](image-4.png)

    TABLE 4: Assorted Transformations on Data Subset; degraded inference performance.
Using our previous IoU threshold optimizing mAP, we start with a baseline of about 0.58. Notably, virtually every transformation, short of brightness changes, has a significant performance degradation. 

A blur on the warehouse camera lens would introduce difficulty for the model in predicting accurate detections, and if it were to produce a detection, there would be greater difficulty for it identifying bounding boxes. We also see from the table that reflection changes to the camera would cause the most degradation of all the transformations. This indicates that our model is sensitive to the positions it perceives; it would benefit from the introduction of rotationally-diverse samples during training. During training, it grew accustomed to certain classes being in certain positions in a frame. Them being in places it rarely sees them in explains why the vertical flip has the greatest decrease in mAP. It does, however, handle brightness changes in the upward direction well; there is almost no change in mAP from the baseline in this regard. 
## Task 5: HNM Sampling Strategy (Parameter Configuration)
### What lambda setting best targets dangerous classes?
To keep the warehouse model current on threats, we need to keep introducing inputs that it finds difficult. After more exposure, the performance should improve. To do this, I used a representative slice (1000 samples from the 5000-sample subset) and modified the HNM parameter configuration. 

![alt text](image-5.png)

    TABLE 5: Hard Negative Mining Param Examination; non-critical classes dominate.
Interestingly, cardboard box as a class consistenly got flagged as hard rather than the dangerous classes I wanted. The fact that fire and smoke do not have many samples in the full dataset is likely reflected in this subset, hence it is not seen often. Introducing transformed data as in task (4) generatively into the training process would expose the model to these classes more; they would also most likely be marked as hard, improving the model's performance against those classes.

Despite this, we can still examine Table 5 and see that the only major difference parameter tuning yielded was when modifying to a noobj-heavy parameter config. It reintroduced images based on how often the model predicted an object was present when there was actually no object present. This configuration led to a 25% change from the baseline. Based on this finding, expanding to the entire 5000+ dataset would indicate that using the noobj-heavy config would lead to fewer false positives during inference.
# Conclusion
We sought to lay the foundation for an object-detection algorithm for use in a warehouse, with a primary focus on worker safety. First, we discovered that model 2 outperforms model 1 on nearly every class. We then partitioned a subset of 5000 frames that are representative of the dataset, with some oversampling of critical classes that are considered dangerous at scale. In an effort to combat false negatives (since FNs can be catastrophic), we traded more false positives. Separately, our IoU of 0.88 reflects a dataset where multiple objects are present often in the same frame; suppression is discouraged as a result. In the spirit of continuously improving the model in a dynamic industrial environment, exploration was done with visual augmentation; we discovered that Gaussian Blur and Vertical Flips severely hamper performance, but turning brightness in the positive direction does not. Finally, different emphases on HNM parameters revealed that we could reduce the number of false positives by weighing the noobj-heavy parameter more.

These findings show us a pipeline open to improvement, but not quite ready for deployment, in my opinion. We are making a conscious decision to be comfortable with more false positives to avert disaster, and that is okay with me. More training is required for nonstandard input in the event that equipment malfunctions; our augmentation findings reflect this. Not only is more augmentation preferable in a future pipeline, but a broader dataset should be sought out since critical classes like fire and smoke are underrepresented. The model at large is not particularly robust against augmentation nor the lack of class representation, but it is a start towards a safe object detector.