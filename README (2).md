# Rice Disease Detection

CNN-based rice disease detection model with geospatial analysis using QGIS.

## Project Overview
- Model: MobileNetV2 (Transfer Learning)
- Dataset: 5,447 rice leaf images
- Classes: Healthy, LeafBlast, BrownSpot, Hispa
- Test Accuracy: 88.44%
- Location: Hamirpur District, Himachal Pradesh

## Disease Classes
| Class | Description |
|-------|-------------|
| Healthy | No disease detected |
| LeafBlast | Magnaporthe oryzae infection |
| BrownSpot | Helminthosporium oryzae |
| Hispa | Dicladispa armigera damage |

## API Endpoints
- GET / : API info
- POST /predict : Upload image, get disease prediction

## Results
- Train Accuracy: 86.60%
- Val Accuracy: 87.52%
- Test Accuracy: 88.44%
