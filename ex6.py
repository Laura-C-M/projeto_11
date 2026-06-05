import cv2
import numpy as np

#Carrega a imagem do disco
#Certifique-se de que o caminho da imagem está correto
img_rgb = cv2.imread('macas.png')
img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
template = cv2.imread('template.png', 0)
#Verifica se a imagem foi carregada corretamente
if img_rgb is None or template is None:
    print("Erro:Não foi possível carregar a imagem. Verifique o caminho do ficheiro.")
else:
    w, h = template.shape[::-1]

    #Realiza o template matching
    #cv2.TM_CCOEFF_NORMED é um dos métodos de comparação
    res = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)

    #define um limiar para a deteção
    threshold = 0.8
    loc = np.where(res >= threshold)

    #desenha retângulos em todas as ocorrências detetadas
    for pt in zip(*loc[::-1]):
        cv2.rectangle(img_rgb, pt, (pt[0]+ w, pt[1]+ h), (0, 255, 0), 2)

    cv2.namedWindow("Template matching", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Template matching", 800, 600)
    cv2.imshow("Template matching", img_rgb)
    cv2.waitKey(0)
    cv2.destroyAllWindows()