import torch
from PIL          import Image, ImageDraw, ImageOps
from sahi         import AutoDetectionModel
from sahi.predict import get_sliced_prediction, predict, get_prediction
from transformers import (
    RTDetrImageProcessor, 
    DetrForObjectDetection
)

class OliwoModel:
    def __init__(self, model_path : str, ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.__base_image_processor__ : RTDetrImageProcessor = RTDetrImageProcessor.from_pretrained(
            model_path, local_files_only = True
        )

        self.__model__ : DetrForObjectDetection = DetrForObjectDetection.from_pretrained(
            model_path, local_files_only = True
        ).to(self.device)

        __detection_classes__ = ['stock']

        self.__detection_model__ = AutoDetectionModel.from_pretrained(
            model_type            = 'huggingface',
            model                 = self.__model__,
            processor             = self.__base_image_processor__,
            confidence_threshold  = 0.8,
            device                = 'cpu'
        )

    
    def predict(self, input_image : Image.Image) -> list[list[float]]:
        prediction_result = get_sliced_prediction(
            input_image,
            self.__detection_model__,
            slice_height = 512,
            slice_width  = 512,
            overlap_height_ratio = 0.3,
            overlap_width_ratio  = 0.3,
            verbose = 0
        )
        
        # Extract bounding boxes
        bounding_boxes = []
        for object_prediction in prediction_result.object_prediction_list:
            bounding_boxes.append(object_prediction.bbox.to_xyxy())
            
        return bounding_boxes
    
    def predict_yolo(self, input_image : Image.Image) -> list[list[float]]:
        img_width, img_height = input_image.size

        prediction_result = get_sliced_prediction(
            input_image,
            self.__detection_model__,
            slice_height = 512,
            slice_width  = 512,
            overlap_height_ratio = 0.3,
            overlap_width_ratio  = 0.3,
            verbose = 0
        )
        
        # Extract bounding boxes
        bounding_boxes = []
        for object_prediction in prediction_result.object_prediction_list:
            x_min, y_min, x_max, y_max = object_prediction.bbox.to_xyxy()
            x_center = (x_min + x_max) / 2.0 / img_width
            y_center = (y_min + y_max) / 2.0 / img_height
            width    = (x_max - x_min) / img_width
            height   = (y_max - y_min) / img_height
            bounding_boxes.append([0, x_center, y_center, width, height])            
        return bounding_boxes

    def draw(self, source_image : Image.Image, predictions : list[list[float]]) -> Image.Image:
        # Convert image to RGBA if not already
        if source_image.mode != 'RGBA':
            source_image = source_image.convert('RGBA')
        
        # Create a new image for overlay
        overlay = Image.new('RGBA', source_image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        # Draw semi-transparent red boxes
        for bbox in predictions:
            draw.rectangle(
                bbox, 
                outline = (255, 0, 0, 128), 
                fill    = (255, 0, 0, 64)
            )
        
        # Composite the overlay with the original image
        combined = Image.alpha_composite(source_image, overlay)
        return combined
    
if __name__ == "__main__":
    print("OLIWO MODEL")
    
    model = OliwoModel('./oliwo_weights')
    
    image_cam : Image.Image = Image.open('./sample_inputs/exsource_1.jpg')
    image_cam : Image.Image = ImageOps.exif_transpose(image_cam)

    #predictions = model.predict(image_cam)
    
    #mask_visual  = model.draw(image_cam, predictions)
    #mask_visual.save('./annotated_images.png')
    
    prediction_yolo = model.predict_yolo(image_cam)

    # export
    
    with open('./target_sample/refrence_image.txt', 'w') as f:
        for coord in prediction_yolo:
            f.write(" ".join(map(str, coord)) + "\n")
    
    image_cam.save('./target_sample/refrence_image.png')
