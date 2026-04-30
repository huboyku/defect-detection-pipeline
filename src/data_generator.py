import os
import cv2
import numpy as np 
import matplotlib.pyplot as plt

IMAGE_SIZE = 128
OUTPUT_DIR = "data/raw"
CLASSES = ["normal", "scratch", "spot"]

def create_base_image() ->np.ndarray:
    #Create a grayscale background with small random noise
    image = np.full((IMAGE_SIZE,IMAGE_SIZE), 40, dtype = np.uint8)
    
    noise = np.random.normal(loc = 0, scale=5, size=(IMAGE_SIZE, IMAGE_SIZE))

    image = image + noise
    
    return np.clip(image, 0, 255).astype(np.uint8)

def add_scratch(image: np.ndarray) -> np.ndarray:
    #Add thin line to the image
    x1 = np.random.randint(10,50)
    y1 = np.random.randint(10,50)
    
    x2 = np.random.randint(70,120)
    y2 = np.random.randint(70,120)
    
    cv2.line(image, (x1,y1), (x2,y2), color=220, thickness =2)
 
    return image 

def add_spot(image: np.ndarray) -> np.ndarray:
    # Add a circular spot defect
    center_x = np.random.randint(30,100)
    center_y = np.random.randint(30,100)
    
    radius = np.random.randint(5, 15)
    
    cv2.circle(image, (center_x, center_y), radius, color=230, thickness=-1)
    
    return image

def generate_image(label: str) -> np.ndarray:
    image = create_base_image()
    
    if label == "scratch":
        image = add_scratch(image)
    elif label == "spot":
        image = add_spot(image)
    elif label == "normal":
        pass
    else:
        raise ValueError(f"Unknown label :{label}")
    
    return image


def generate_dataset(num_images_per_class: int = 100) -> None:
    
    for label in CLASSES:
        class_dir = os.path.join(OUTPUT_DIR,label)
        os.makedirs(class_dir, exist_ok=True)
        
        for i in range(num_images_per_class):
            image = generate_image(label)
            output_path = os.path.join(class_dir, f"{label}_{i}.png")
            cv2.imwrite(output_path,image)
            
        
    print(f"Generated dataset in {OUTPUT_DIR}")
    
if __name__ =="__main__":
    generate_dataset()
    
    img = cv2.imread("data/raw/scratch/scratch_0.png", 0)
    plt.imshow(img, cmap="gray")
    plt.savefig("debug.png")