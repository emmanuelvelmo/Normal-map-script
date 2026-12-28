import io # Manejo de flujos en memoria para exportar modelo ONNX
import json # Lectura y escritura de archivos glTF en formato JSON
import pathlib # Manejo moderno de rutas de archivos y directorios
import warnings # Supresión de advertencias en terminal
import cv2 # OpenCV: lectura y escritura de imágenes
import numpy # Operaciones con arrays numéricos para el procesamiento
import torch # Exportación del modelo PyTorch a formato ONNX
import spandrel # Carga automática de arquitecturas de modelos (.pth)
import onnxruntime # Ejecución de modelos en GPU DirectML, CUDA o CPU

warnings.filterwarnings("ignore") # Ocultar advertencias de PyTorch y Spandrel en consola
onnxruntime.set_default_logger_severity(3) # Limitar logs de ONNX Runtime únicamente a errores críticos

# VARIABLES GLOBALES
directorio_entrada = "" # Directorio ingresado por el usuario
ruta_script = pathlib.Path(__file__).resolve().parent # Directorio absoluto del script
ruta_modelo = None # Ruta del archivo pth encontrado
sesion_normal = None # Sesión de inferencia ONNX cargada
nombre_entrada = "" # Nombre del nodo de entrada del modelo ONNX
dispositivo_activo = "" # Nombre del proveedor de ejecución cargado
tamano_bloque = 64 # Tamaño fijo del bloque para inferencia ONNX
solapamiento_bloque = 8 # Margen de solapamiento entre bloques para evitar costuras

# FUNCIONES
# Ejecuta inferencia ONNX sobre un bloque RGB de tamaño fijo 64x64
def procesar_bloque_onnx(bloque_rgb):
    global sesion_normal, nombre_entrada
    
    # Normalizar valores a rango 0-1 en formato float32
    array_bloque = bloque_rgb.astype(numpy.float32) / 255.0
    
    # Reordenar dimensiones de (alto, ancho, canales) a (1, canales, alto, ancho)
    array_bloque = numpy.expand_dims(numpy.transpose(array_bloque, (2, 0, 1)), axis = 0)
    
    # Ejecutar inferencia en GPU o CPU
    salida_modelo = sesion_normal.run(None, {nombre_entrada: array_bloque})[0]
    
    # Reordenar dimensiones de vuelta a (alto, ancho, canales)
    bloque_salida = numpy.transpose(numpy.squeeze(salida_modelo, axis = 0), (1, 2, 0))
    
    # Desnormalizar y limitar valores a rango 0-255
    return numpy.clip(bloque_salida * 255.0, 0, 255).astype(numpy.uint8)

# Reconstruye una imagen RGB completa a escala 1x dividiéndola en bloques con solapamiento
def inferencia_por_bloques(imagen_rgb):
    global tamano_bloque, solapamiento_bloque
    
    alto_orig, ancho_orig = imagen_rgb.shape[:2] # Obtener dimensiones originales
    paso_val = tamano_bloque - (solapamiento_bloque * 2) # Área útil por bloque sin bordes
    
    # Rellenar imagen con bordes reflejados para cubrir múltiplos exactos de bloques
    pad_sup = solapamiento_bloque
    pad_izq = solapamiento_bloque
    pad_inf = (paso_val - (alto_orig % paso_val)) % paso_val + solapamiento_bloque
    pad_der = (paso_val - (ancho_orig % paso_val)) % paso_val + solapamiento_bloque
    
    imagen_rellena = cv2.copyMakeBorder(imagen_rgb, pad_sup, pad_inf, pad_izq, pad_der, cv2.BORDER_REFLECT_101)
    alto_relleno, ancho_relleno = imagen_rellena.shape[:2]
    
    # Crear lienzo vacío a escala 1x para ensamblar los bloques procesados
    lienzo_1x = numpy.zeros((alto_relleno, ancho_relleno, 3), dtype = numpy.uint8)
    
    # Recorrer la imagen en bloques de 64x64
    for y_val in range(0, alto_relleno - tamano_bloque + 1, paso_val):
        for x_val in range(0, ancho_relleno - tamano_bloque + 1, paso_val):
            bloque_entrada = imagen_rellena[y_val : y_val + tamano_bloque, x_val : x_val + tamano_bloque]
            bloque_1x = procesar_bloque_onnx(bloque_entrada)
            
            # Calcular coordenadas internas recortando el solapamiento para evitar bordes
            dest_y1 = y_val + solapamiento_bloque
            dest_y2 = y_val + tamano_bloque - solapamiento_bloque
            dest_x1 = x_val + solapamiento_bloque
            dest_x2 = x_val + tamano_bloque - solapamiento_bloque
            
            lienzo_1x[dest_y1 : dest_y2, dest_x1 : dest_x2] = bloque_1x[solapamiento_bloque : tamano_bloque - solapamiento_bloque, solapamiento_bloque : tamano_bloque - solapamiento_bloque]
    
    # Recortar el área correspondiente a la imagen original sin el relleno
    return lienzo_1x[pad_sup : pad_sup + alto_orig, pad_izq : pad_izq + ancho_orig]

# Genera el archivo normal map PNG con compresión máxima a partir de una textura base
def generar_mapa_normal(ruta_textura_base, ruta_textura_normal):
    # Omitir inferencia si el archivo normal map ya fue generado previamente
    if ruta_textura_normal.exists():
        return True
    
    # Cargar imagen desde archivo ignorando canal alfa
    imagen_bgr = cv2.imread(str(ruta_textura_base), cv2.IMREAD_COLOR)
    
    # Verificar que la imagen se cargó correctamente
    if imagen_bgr is None:
        return False
    
    # Convertir a RGB, ejecutar inferencia y devolver a formato BGR
    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    normal_rgb = inferencia_por_bloques(imagen_rgb)
    normal_bgr = cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR)
    
    # Guardar normal map en formato PNG con compresión máxima sin pérdida
    return cv2.imwrite(str(ruta_textura_normal), normal_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])

# Procesa un archivo glTF individual, genera sus normal maps y los incrusta en sus materiales
def procesar_archivo_gltf(ruta_gltf):
    # Leer contenido JSON del archivo glTF
    with open(ruta_gltf, 'r', encoding = 'utf-8') as archivo_lectura:
        datos_gltf = json.load(archivo_lectura)
    
    # Verificar que existan materiales, texturas e imágenes en el modelo
    if 'materials' not in datos_gltf or 'textures' not in datos_gltf or 'images' not in datos_gltf:
        return False
    
    lista_materiales = datos_gltf['materials']
    lista_texturas = datos_gltf['textures']
    lista_imagenes = datos_gltf['images']
    gltf_modificado = False # Bandera para controlar si hubo cambios en el archivo
    mapa_normals_registrados = {} # Diccionario para reutilizar índices de normal maps ya añadidos
    
    # Registrar normal maps previamente existentes en la lista de imágenes
    for indice_img, obj_imagen in enumerate(lista_imagenes):
        if 'uri' in obj_imagen:
            mapa_normals_registrados[obj_imagen['uri']] = indice_img
    
    # Recorrer materiales del modelo glTF
    for material_iter in lista_materiales:
        # Omitir material si ya posee un normal map asignado
        if 'normalTexture' in material_iter:
            continue
        
        # Verificar que el material tenga textura base definida
        if 'pbrMetallicRoughness' not in material_iter or 'baseColorTexture' not in material_iter['pbrMetallicRoughness']:
            continue
        
        indice_tex_base = material_iter['pbrMetallicRoughness']['baseColorTexture']['index']
        
        # Validar índice de textura e imagen base
        if indice_tex_base >= len(lista_texturas) or 'source' not in lista_texturas[indice_tex_base]:
            continue
        
        indice_img_base = lista_texturas[indice_tex_base]['source']
        
        if indice_img_base >= len(lista_imagenes) or 'uri' not in lista_imagenes[indice_img_base]:
            continue
        
        uri_base = lista_imagenes[indice_img_base]['uri']
        ruta_textura_base = ruta_gltf.parent / uri_base
        
        # Verificar que la textura base exista y sea un archivo PNG
        if not ruta_textura_base.is_file() or ruta_textura_base.suffix.lower() != '.png':
            continue
        
        # Construir nombre y ruta relativa para el archivo normal map
        nombre_normal = f"{ruta_textura_base.stem}_normal.png"
        ruta_textura_normal = ruta_textura_base.with_name(nombre_normal)
        uri_normal = str(pathlib.Path(uri_base).with_name(nombre_normal)).replace('\\', '/')
        
        # Generar textura normal map mediante el modelo ONNX
        if not generar_mapa_normal(ruta_textura_base, ruta_textura_normal):
            continue
        
        # Obtener o registrar índice de imagen para el normal map
        if uri_normal in mapa_normals_registrados:
            indice_img_normal = mapa_normals_registrados[uri_normal]
        else:
            lista_imagenes.append({'name': ruta_textura_normal.stem, 'uri': uri_normal})
            indice_img_normal = len(lista_imagenes) - 1
            mapa_normals_registrados[uri_normal] = indice_img_normal
        
        # Obtener sampler original si existe
        sampler_val = lista_texturas[indice_tex_base].get('sampler', 0)
        
        # Registrar nueva entrada de textura para el normal map
        lista_texturas.append({'sampler': sampler_val, 'source': indice_img_normal})
        indice_tex_normal = len(lista_texturas) - 1
        
        # Asignar normalTexture al material
        material_iter['normalTexture'] = {'index': indice_tex_normal, 'scale': 1.0}
        
        # Ajustar rugosidad si viene en cero para permitir respuesta especular al relieve
        if material_iter['pbrMetallicRoughness'].get('roughnessFactor', 1.0) == 0.0:
            material_iter['pbrMetallicRoughness']['roughnessFactor'] = 0.45
        
        gltf_modificado = True
    
    # Sobrescribir archivo glTF únicamente si se realizaron modificaciones
    if gltf_modificado:
        ruta_temporal = ruta_gltf.with_name(f"{ruta_gltf.stem}_temp{ruta_gltf.suffix}")
        
        with open(ruta_temporal, 'w', encoding = 'utf-8') as archivo_escritura:
            json.dump(datos_gltf, archivo_escritura, indent = 2)
        
        ruta_gltf.unlink() # Eliminar archivo original
        ruta_temporal.rename(ruta_gltf) # Renombrar temporal al nombre original
        return True
    
    return False

# Busca recursivamente archivos glTF con carpeta TXTR válida y procesa cada modelo
def procesar_directorio_gltf():
    global directorio_entrada
    
    # Mostrar separador visual para inicio de resultados
    print("-" * 36)
    
    cont_archivos = 0 # Contador de archivos glTF procesados
    # Buscar archivos glTF recursivamente en el directorio
    for archivo_gltf in pathlib.Path(directorio_entrada).rglob('*.gltf'):
        if not archivo_gltf.is_file():
            continue
        carpeta_txtr = archivo_gltf.parent / 'TXTR' # Carpeta estricta TXTR junto al modelo
        # Verificar que exista la carpeta TXTR y contenga al menos un archivo PNG
        if not carpeta_txtr.is_dir():
            continue
        tiene_png = False # Bandera para comprobar presencia de imágenes PNG
        for archivo_png in carpeta_txtr.glob('*.png'):
            if archivo_png.is_file():
                tiene_png = True
                break
        if not tiene_png:
            continue
        try:
            # Procesar modelo glTF e incrustar normal maps
            if procesar_archivo_gltf(archivo_gltf):
                print(f"{archivo_gltf.stem} processed")
                cont_archivos += 1
        except Exception as e:
            print(f"Error: {archivo_gltf.stem}")
    # En caso de no procesar ningún archivo glTF
    if cont_archivos == 0:
        print("No glTF files processed")
    # Mostrar separador final
    print("-" * 36 + "\n")

# Busca el archivo pth, lo convierte en memoria y crea la sesión en DirectML, Cuda o CPU
def cargar_modelo():
    global ruta_modelo, nombre_entrada, dispositivo_activo, tamano_bloque
    # Buscar el primer archivo pth en el directorio del script (no recursivo)
    for archivo_iter in ruta_script.glob('*.pth'):
        ruta_modelo = archivo_iter
        break # Cierra el ciclo For
    # Verificar que se encontró el archivo del modelo
    if ruta_modelo is None:
        return None
    # Cargar modelo y detectar arquitectura automáticamente
    descriptor_modelo = spandrel.ModelLoader().load_from_file(str(ruta_modelo))
    modelo_pytorch = descriptor_modelo.model.eval().cpu()
    # Exportar modelo a formato ONNX en memoria con tamaño fijo de bloque
    buffer_onnx = io.BytesIO()
    entrada_prueba = torch.randn(1, 3, tamano_bloque, tamano_bloque)
    torch.onnx.export(modelo_pytorch, entrada_prueba, buffer_onnx, input_names = ['input'], output_names = ['output'], opset_version = 17, dynamo = False)
    # Filtrar proveedores disponibles en el sistema según prioridad (Nvidia, AMD, CPU)
    proveedores_disponibles = onnxruntime.get_available_providers()
    proveedores_prioridad = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    proveedores_lista = [p for p in proveedores_prioridad if p in proveedores_disponibles]
    # Crear sesión de inferencia con los proveedores compatibles
    sesion_cargada = onnxruntime.InferenceSession(buffer_onnx.getvalue(), providers = proveedores_lista)
    nombre_entrada = sesion_cargada.get_inputs()[0].name
    # Identificar el proveedor activo asignado por la sesión
    proveedor_actual = sesion_cargada.get_providers()[0]
    if proveedor_actual == 'CUDAExecutionProvider':
        dispositivo_activo = "Cuda"
    elif proveedor_actual == 'DmlExecutionProvider':
        dispositivo_activo = "DirectML"
    else:
        dispositivo_activo = "CPU"
    return sesion_cargada

# PUNTO DE PARTIDA

# Cargar modelo de generación de normal maps al inicio
try:
    sesion_normal = cargar_modelo()
except Exception as e:
    sesion_normal = None

# Verificar que el modelo se cargó correctamente
if sesion_normal is None:
    print("Model file not found")
    # Detener el programa
    input()
else:
    # Mostrar dispositivo activo y salto de línea previo al bucle
    print(f"{dispositivo_activo}\n")
    # Bucle principal del programa
    while True:
        try:
            # Solicitar directorio de entrada
            while True:
                directorio_entrada = input("Enter directory: ").strip('"\'')
                # Verificar que el directorio exista
                if not pathlib.Path(directorio_entrada).exists():
                    print("Wrong directory\n")
                else:
                    break
            # Ejecutar generación de normal maps e inyección en glTF
            procesar_directorio_gltf()
        except Exception as e:
            print(f"Error: {e}\n")