# Local trajectory test clips

Choose **Local trajectory tests** in the app's **Test clip** menu and press **Run sample**. The trajectory pane locks onto one track. Use its dropdown to switch vehicles. A cyan line shows the observed trail and an orange dot shows the latest position. Axes stay fixed in the camera-relative plane. A track that leaves view retains its last observed trail. **Model path** optionally adds the learned model's dashed estimate.

- **lane-change.mp4**, a muted, scaled 10-second excerpt starting at 00:06. It shows traffic moving across the camera view. Wikimedia Commons marks the original as public-domain automated footage. [Source footage and provenance](https://commons.wikimedia.org/wiki/File:Multiple_cars_rear-end_collision_on_highway.webm).
- **follow-traffic.mp4**, a muted, scaled 14-second excerpt starting at 00:32. It shows vehicles moving along a highway. The excerpt is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with footage by Illegitimate Barrister. [Source footage and attribution](https://commons.wikimedia.org/wiki/File:Driving_from_Broad_Creek_to_Jennifer_Road_in_Annapolis,_Maryland_(1_June_2026).webm).

The plots use relative position estimates. The clips contain no calibrated position ground truth.

## Browser verification

- [Lane change · four views](screenshots/lane-change-four-views.png)
- [Following traffic · four views](screenshots/follow-traffic-four-views.png)
- [Following traffic · enlarged relative depth](screenshots/follow-traffic-depth-detail.png)

The browser tests verified motion arrows, multiple segmentation colors, a populated depth heatmap, an observed trajectory with more than eight samples, and a vehicle selection that remained stable during playback. The screenshots come from actual browser sessions. Optical flow includes motion caused by the moving camera, and relative depth does not measure meters.
