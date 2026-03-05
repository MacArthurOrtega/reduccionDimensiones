from matplotlib import pyplot as plt


def graph_data(input_data, output_data, label):
    # Create the figure
    fig = plt.figure()
    fig.set_tight_layout({"pad": 1, "w_pad": 3, "h_pad": 1})
    ax3D = fig.add_subplot(131, projection='3d')
    ax3DR = fig.add_subplot(132, projection='3d')
    ax2D = fig.add_subplot(133)
    # Generate the values
    x_input_data = input_data[:, 0]
    y_input_data = input_data[:, 1]
    z_input_data = input_data[:, 2]
    # Grafica los datos en 3D
    ax3D.scatter(x_input_data, y_input_data, z_input_data, c=label)
    ax3D.set_xlabel('Eje X')
    ax3D.set_ylabel('Eje Y')
    ax3D.set_zlabel('Eje Z')
    ax3D.set_title('Datos originales')
    # Grafica de datos en 3D
    x_output_data = output_data[:, 0]
    y_output_data = output_data[:, 1]
    z_output_data = output_data[:, 2]
    ax3DR.scatter(x_output_data, y_output_data, z_output_data, c=label)
    ax3DR.set_xlabel('Eje X')
    ax3DR.set_ylabel('Eje Y')
    ax3DR.set_zlabel('Eje Z')
    ax3DR.set_title('Datos - 3 dimensiones')
    # # Grafica de datos en 2D
    x_output_data = output_data[:, 0]
    y_output_data = output_data[:, 1]
    ax2D.scatter(x_output_data, y_output_data, c=label)
    ax2D.set_xlabel('Eje X')
    ax2D.set_ylabel('Eje Y')
    ax2D.set_title('Datos - 2 dimensiones')
    plt.show()
