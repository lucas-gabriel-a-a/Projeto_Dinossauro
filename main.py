import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Índices dos landmarks (MediaPipe Hands)
TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
THUMB_TIP = 4
THUMB_MCP = 2
WRIST = 0

MARGEM = 0.02           # tolerância para dedos (aberto/fechado)
MARGEM_POLEGAR = 0.06   # o quanto o polegar precisa estar acima/abaixo para contar
COOLDOWN_PULO = 0.5     # segundos mínimos entre pulos


def dedo_esticado(lm, tip_idx, pip_idx):
    return lm[tip_idx].y < lm[pip_idx].y - MARGEM


def dedo_fechado(lm, tip_idx, pip_idx):
    return lm[tip_idx].y > lm[pip_idx].y - MARGEM


def indicador_para_cima(lm):
    """Indicador esticado e os outros 3 dedos (sem polegar) fechados."""
    indicador_ok = dedo_esticado(lm, TIPS["index"], PIPS["index"])
    resto_fechado = all(
        dedo_fechado(lm, TIPS[nome], PIPS[nome]) for nome in ("middle", "ring", "pinky")
    )
    return indicador_ok and resto_fechado


def mao_fechada(lm):
    """Todos os 4 dedos (sem polegar) fechados — usado como base do punho."""
    return all(dedo_fechado(lm, TIPS[nome], PIPS[nome]) for nome in TIPS)


def polegar_para_cima(lm):
    """Mão fechada com o polegar esticado para cima."""
    return (
        mao_fechada(lm)
        and lm[THUMB_TIP].y < lm[THUMB_MCP].y - MARGEM_POLEGAR
        and lm[THUMB_TIP].y < lm[WRIST].y
    )


def main():
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    estado_anterior = "NEUTRO"   # NEUTRO, PUNHO, INDICADOR_CIMA, POLEGAR_CIMA
    abaixando = False
    ultimo_pulo = 0.0

    print("Clique na aba do jogo (chrome://dino) para dar foco a ela.")
    print("Você tem alguns segundos antes de a webcam iniciar...")
    time.sleep(3)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # espelha, fica mais natural
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(rgb)

        estado_atual = "NEUTRO"

        if resultado.multi_hand_landmarks:
            lm = resultado.multi_hand_landmarks[0].landmark
            mp_draw.draw_landmarks(
                frame, resultado.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS
            )

            if indicador_para_cima(lm):
                estado_atual = "INDICADOR_CIMA"
            elif polegar_para_cima(lm):
                estado_atual = "POLEGAR_CIMA"
            elif mao_fechada(lm):
                estado_atual = "PUNHO"

        # --- Ação: PULAR ---
        # Dispara ao ENTRAR no estado INDICADOR_CIMA (vindo de qualquer outro estado)
        if estado_atual == "INDICADOR_CIMA" and estado_anterior != "INDICADOR_CIMA":
            agora = time.time()
            if agora - ultimo_pulo > COOLDOWN_PULO:
                pyautogui.press("up")
                ultimo_pulo = agora
                print("PULO!")

        # --- Ação: ABAIXAR ---
        if estado_atual == "POLEGAR_CIMA" and not abaixando:
            pyautogui.keyDown("down")
            abaixando = True
            print("ABAIXANDO...")
        elif estado_atual != "POLEGAR_CIMA" and abaixando:
            pyautogui.keyUp("down")
            abaixando = False
            print("levantou")

        estado_anterior = estado_atual

        cv2.putText(
            frame, f"Estado: {estado_atual}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        cv2.putText(
            frame, "ESC ou 'q' para sair", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1
        )
        cv2.imshow("Controle por gestos - Dino", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == 27:  # 27 = ESC
            break

    if abaixando:
        pyautogui.keyUp("down")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()