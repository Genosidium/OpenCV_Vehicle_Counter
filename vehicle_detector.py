"""
Vehicle Detection and Counting System
Detecta y cuenta vehículos en imágenes y videos usando OpenCV
"""

__copyright__ = "Copyright(C) 2025 Juan David del Rio"
__license__ = "GPLv3"
__credits__ = ["Juan David del Rio"]
__version__ = "1.0"
__maintainer__ = "Juan David del Rio"
__email__ = "juandel@pi.edu.co"
__status__ = "Production"

import cv2
import argparse
import os
from datetime import datetime


class VehicleDetector:
    """Clase para detección y conteo de vehículos"""
    
    def __init__(self, cascade_path='haarcascade_car.xml'):
        """
        Inicializa el detector de vehículos
        
        Args:
            cascade_path: Ruta al archivo XML del clasificador en cascada
        """
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"No se encontró el modelo: {cascade_path}")
        
        self.car_cascade = cv2.CascadeClassifier(cascade_path)
        self.vehicle_count = 0
        self.detected_vehicles = []
        
    def detect_vehicles(self, frame):
        """
        Detecta vehículos en un fotograma
        
        Args:
            frame: Imagen/fotograma a procesar
            
        Returns:
            frame_with_boxes: Fotograma con rectángulos dibujados
            num_vehicles: Número de vehículos detectados
        """
        # Convertir a escala de grises
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detectar vehículos usando el clasificador en cascada
        vehicles = self.car_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Dibujar rectángulos alrededor de los vehículos detectados
        for (x, y, w, h) in vehicles:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                frame,
                'Vehiculo',
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )
        
        return frame, len(vehicles)
    
    def process_image(self, image_path, output_path=None):
        """
        Procesa una imagen y detecta vehículos
        
        Args:
            image_path: Ruta de la imagen a procesar
            output_path: Ruta para guardar la imagen procesada (opcional)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"No se encontró la imagen: {image_path}")
        
        # Leer imagen
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"No se pudo leer la imagen: {image_path}")
        
        # Detectar vehículos
        processed_image, vehicle_count = self.detect_vehicles(image)
        
        # Agregar contador en la imagen
        cv2.putText(
            processed_image,
            f'Total Vehiculos: {vehicle_count}',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        print(f"Vehículos detectados en la imagen: {vehicle_count}")
        
        # Mostrar imagen
        cv2.imshow('Deteccion de Vehiculos', processed_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Guardar imagen procesada si se especifica ruta
        if output_path:
            cv2.imwrite(output_path, processed_image)
            print(f"Imagen guardada en: {output_path}")
        
        return vehicle_count
    
    def process_video(self, video_path, output_path=None, frame_skip=5):
        """
        Procesa un video y detecta vehículos
        
        Args:
            video_path: Ruta del video a procesar
            output_path: Ruta para guardar el video procesado (opcional)
            frame_skip: Procesar cada N fotogramas (para ralentizar)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"No se encontró el video: {video_path}")
        
        # Abrir video
        capture = cv2.VideoCapture(video_path)
        
        if not capture.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        # Obtener propiedades del video
        fps = int(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Procesando video: {video_path}")
        print(f"FPS: {fps}, Resolución: {width}x{height}, Fotogramas: {total_frames}")
        
        # Configurar writer si se va a guardar
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        max_vehicles = 0
        total_detections = 0
        
        while True:
            ret, frame = capture.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Procesar solo cada N fotogramas
            if frame_count % frame_skip == 0:
                processed_frame, vehicle_count = self.detect_vehicles(frame)
                
                # Actualizar estadísticas
                total_detections += vehicle_count
                max_vehicles = max(max_vehicles, vehicle_count)
                
                # Agregar información en el fotograma
                cv2.putText(
                    processed_frame,
                    f'Frame: {frame_count}/{total_frames}',
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
                cv2.putText(
                    processed_frame,
                    f'Vehiculos: {vehicle_count}',
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    processed_frame,
                    f'Maximo: {max_vehicles}',
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )
                
                # Mostrar fotograma
                cv2.imshow('Deteccion de Vehiculos - Video', processed_frame)
                
                # Guardar fotograma si se está grabando
                if writer:
                    writer.write(processed_frame)
                
                # Salir con ESC
                if cv2.waitKey(27) == 27:
                    print("Detección cancelada por el usuario")
                    break
            else:
                # Para fotogramas no procesados, solo mostrar
                cv2.imshow('Deteccion de Vehiculos - Video', frame)
                if cv2.waitKey(1) == 27:
                    break
        
        # Liberar recursos
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Mostrar estadísticas finales
        avg_vehicles = total_detections / (total_frames / frame_skip) if total_frames > 0 else 0
        print(f"\n=== ESTADÍSTICAS FINALES ===")
        print(f"Fotogramas procesados: {frame_count}")
        print(f"Máximo de vehículos en un fotograma: {max_vehicles}")
        print(f"Promedio de vehículos detectados: {avg_vehicles:.2f}")
        
        if output_path:
            print(f"Video guardado en: {output_path}")
        
        return max_vehicles, avg_vehicles


def main():
    """Función principal"""
    parser = argparse.ArgumentParser(
        description='Sistema de Detección y Conteo de Vehículos'
    )
    parser.add_argument(
        '--input',
        '-i',
        required=True,
        help='Ruta del archivo de entrada (imagen o video)'
    )
    parser.add_argument(
        '--output',
        '-o',
        help='Ruta del archivo de salida (opcional)'
    )
    parser.add_argument(
        '--model',
        '-m',
        default='haarcascade_car.xml',
        help='Ruta al modelo XML (default: haarcascade_car.xml)'
    )
    parser.add_argument(
        '--type',
        '-t',
        choices=['image', 'video', 'auto'],
        default='auto',
        help='Tipo de entrada (default: auto)'
    )
    parser.add_argument(
        '--frame-skip',
        '-f',
        type=int,
        default=5,
        help='Procesar cada N fotogramas en video (default: 5)'
    )
    
    args = parser.parse_args()
    
    # Determinar tipo de archivo
    input_path = args.input
    file_ext = os.path.splitext(input_path)[1].lower()
    
    if args.type == 'auto':
        if file_ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            file_type = 'image'
        elif file_ext in ['.mp4', '.avi', '.mov', '.mkv']:
            file_type = 'video'
        else:
            print(f"Error: Extensión de archivo no reconocida: {file_ext}")
            return
    else:
        file_type = args.type
    
    try:
        # Crear detector
        detector = VehicleDetector(cascade_path=args.model)
        
        # Procesar según tipo
        if file_type == 'image':
            detector.process_image(input_path, args.output)
        else:
            detector.process_video(input_path, args.output, args.frame_skip)
            
    except Exception as e:
        print(f"Error durante el procesamiento: {str(e)}")
        return


if __name__ == "__main__":
    main()