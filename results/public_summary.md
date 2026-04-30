# Public Result Summary

This file contains only a sanitized headline summary for the public repository. Full logs, weights, full ablation tables, detailed parameters, and unpublished paper materials are intentionally excluded.

## Main Comparison

| Method | Clean mAP50 | Pitch mAP50 | Yaw mAP50 |
| --- | ---: | ---: | ---: |
| YOLOv8n baseline | 0.90201 | 0.82292 | 0.79481 |
| 1:1 mixed view-distortion training | 0.90237 | 0.854 | 0.832 |

## Extreme-view Subset

| Method | Extreme-view mAP50 |
| --- | ---: |
| YOLOv8n baseline | 0.746 |
| 1:1 mixed view-distortion training | 0.782 |

## Public Takeaway

The 1:1 mixed clean/view-distorted training setting improved pitch, yaw, and extreme-view robustness while preserving clean mAP50 in the private experiment record.
