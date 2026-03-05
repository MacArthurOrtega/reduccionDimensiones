from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from api.code.kernel_join import kernel_join, kernel_quality_curve, kernel_matrix
import numpy as np
import json

# Create your views here.


class KernelJoin(APIView):
    def get(self, request):
        try:
            # Se declara las variables para los alfa que son enviados como parámetros desde el front. Por default es 0
            alfa_1 = float(
                request.query_params['alfa_1']) if 'alfa_1' in request.query_params else 0
            alfa_2 = float(
                request.query_params['alfa_2']) if 'alfa_2' in request.query_params else 0
            alfa_3 = float(
                request.query_params['alfa_3']) if 'alfa_3' in request.query_params else 0
            alfa_4 = float(
                request.query_params['alfa_4']) if 'alfa_4' in request.query_params else 0
            alfa_5 = float(
                request.query_params['alfa_5']) if 'alfa_5' in request.query_params else 0
            alfa_6 = float(
                request.query_params['alfa_6']) if 'alfa_6' in request.query_params else 0
            alfa_7 = float(
                request.query_params['alfa_7']) if 'alfa_7' in request.query_params else 0
            alfa_8 = float(
                request.query_params['alfa_8']) if 'alfa_8' in request.query_params else 0
            # Se obtiene el número de dimensiones a las que se va a reducir. Por default es 2
            num_dim = int(
                request.query_params['num_dim']) if 'num_dim' in request.query_params else 2
            # Se obtiene el tipo de dataset que se debe utilizar. Por default es 'sphere'
            type_dataset = request.query_params['type_dataset'] if 'type_dataset' in request.query_params else 'sphere'
            # Se realiza el PCA
            pca_data = kernel_join(
                alfa_1, alfa_2, alfa_3, alfa_4, alfa_5, alfa_6, alfa_7, alfa_8, num_dim, type_dataset)
            return Response(pca_data, status=status.HTTP_200_OK)
        except Exception as identifier:
            print(identifier)
            return Response({"message": "Error al obtener datos"}, status=status.HTTP_400_BAD_REQUEST)


class KernelJoin(APIView):
    def get(self, request):
        try:
            # Se declara las variables para los alfa que son enviados como parámetros desde el front. Por default es 0
            alfa_1 = float(
                request.query_params['alfa_1']) if 'alfa_1' in request.query_params else 0
            alfa_2 = float(
                request.query_params['alfa_2']) if 'alfa_2' in request.query_params else 0
            alfa_3 = float(
                request.query_params['alfa_3']) if 'alfa_3' in request.query_params else 0
            alfa_4 = float(
                request.query_params['alfa_4']) if 'alfa_4' in request.query_params else 0
            alfa_5 = float(
                request.query_params['alfa_5']) if 'alfa_5' in request.query_params else 0
            alfa_6 = float(
                request.query_params['alfa_6']) if 'alfa_6' in request.query_params else 0
            alfa_7 = float(
                request.query_params['alfa_7']) if 'alfa_7' in request.query_params else 0
            alfa_8 = float(
                request.query_params['alfa_8']) if 'alfa_8' in request.query_params else 0
            # Se obtiene el número de dimensiones a las que se va a reducir. Por default es 2
            num_dim = int(
                request.query_params['num_dim']) if 'num_dim' in request.query_params else 2
            # Se obtiene el tipo de dataset que se debe utilizar. Por default es 'sphere'
            type_dataset = request.query_params['type_dataset'] if 'type_dataset' in request.query_params else 'sphere'
            # Se realiza el PCA
            pca_data = kernel_join(
                alfa_1, alfa_2, alfa_3, alfa_4, alfa_5, alfa_6, alfa_7, alfa_8, num_dim, type_dataset)
            return Response(pca_data, status=status.HTTP_200_OK)
        except Exception as identifier:
            print(identifier)
            return Response({"message": "Error al obtener datos"}, status=status.HTTP_400_BAD_REQUEST)


class KernelMatrix(APIView):
    def get(self, request):
        try:
            # Se declara las variables para los alfa que son enviados como parámetros desde el front. Por default es 0
            alfa_1 = float(
                request.query_params['alfa_1']) if 'alfa_1' in request.query_params else 0
            alfa_2 = float(
                request.query_params['alfa_2']) if 'alfa_2' in request.query_params else 0
            alfa_3 = float(
                request.query_params['alfa_3']) if 'alfa_3' in request.query_params else 0
            alfa_4 = float(
                request.query_params['alfa_4']) if 'alfa_4' in request.query_params else 0
            # Se obtiene el número de dimensiones a las que se va a reducir. Por default es 2
            num_dim = int(
                request.query_params['num_dim']) if 'num_dim' in request.query_params else 2
            # Se obtiene el tipo de dataset que se debe utilizar. Por default es 'sphere'
            type_dataset = request.query_params['type_dataset'] if 'type_dataset' in request.query_params else 'sphere'
            method_type = request.query_params['method_type'] if 'method_type' in request.query_params else 'kernel'
            # Se realiza el PCA
            pca_data = kernel_matrix(
                alfa_1, alfa_2, alfa_3, alfa_4,  num_dim, type_dataset, method_type)
            return Response(pca_data, status=status.HTTP_200_OK)
        except Exception as identifier:
            print(identifier)
            return Response({"message": "Error al obtener datos"}, status=status.HTTP_400_BAD_REQUEST)


class KernelQualityCurve(APIView):
    def post(self, request):
        try:
            data_rd = []
            x_data = np.array(json.loads(request.data['x']))
            y_data = np.array(json.loads(request.data['y']))
            if ('z' in request.data):
                z_data = np.array(json.loads(request.data['z']))
                data_rd = np.concatenate((x_data.reshape(len(x_data), 1), y_data.reshape(
                    len(y_data), 1), z_data.reshape(len(z_data), 1)), axis=1)
            else:
                data_rd = np.concatenate(
                    (x_data.reshape(len(x_data), 1), y_data.reshape(len(y_data), 1)), axis=1)
            type_dataset = request.data['type_dataset']
            quality_curve_result = kernel_quality_curve(data_rd, type_dataset)
            return Response(quality_curve_result, status=status.HTTP_200_OK)
        except Exception as identifier:
            print(identifier)
            return Response({"message": "Error al obtener la curva de calidad"}, status=status.HTTP_400_BAD_REQUEST)
