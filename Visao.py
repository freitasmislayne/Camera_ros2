#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


class CameraProcessor(Node):
    def __init__(self):
        super().__init__('camera_processor')
        self.bridge = CvBridge()

        # Subscrição da imagem bruta do Gazebo
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Publicador para a imagem processada
        self.publisher = self.create_publisher(Image, '/camera/image_edges', 10)

        # Cria janelas uma vez só
        cv2.namedWindow('Imagem Original', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Máscara Vermelha', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Contornos em Azul', cv2.WINDOW_NORMAL)

        self.get_logger().info('Nó de visão iniciado e ouvindo /camera/image_raw')

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Erro ao converter imagem: {e}')
            return

        # Converte para HSV
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # Faixas de vermelho em HSV
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        # Encontra contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Desenha contornos azuis
        result = cv_image.copy()
        cv2.drawContours(result, contours, -1, (255, 0, 0), 2)

        # Atualiza janelas (sem abrir novas)
        cv2.imshow('Imagem Original', cv_image)
        cv2.imshow('Máscara Vermelha', mask)
        cv2.imshow('Contornos em Azul', result)
        cv2.waitKey(1)

        # Publica imagem processada
        try:
            ros_image = self.bridge.cv2_to_imgmsg(result, encoding='bgr8')
            self.publisher.publish(ros_image)
        except Exception as e:
            self.get_logger().error(f'Erro ao publicar imagem: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = CameraProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()