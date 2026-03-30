import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FACE_CASCADE_NAME = cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
EYE_CASCADE_NAME = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="0",
        help="Zdroj videa: index kamery (0,1,...) nebo cesta k videosouboru.",
    )
    parser.add_argument(
        "--missing-seconds",
        type=float,
        default=5.0,
        help="Jak dlouho nesmí být oči detekovány po předchozí detekci (default: 5.0 s).",
    )
    parser.add_argument(
        "--output-dir",
        default="detections",
        help="Složka pro uložení screenshotů.",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.05,
        help="Scale factor pro detectMultiScale (default: 1.05).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Maximální počet snímků za sekundu pro zpracování (default: 30.0).",
    )
    return parser.parse_args()


def put_overlay_text(frame, text: str, y: int, color=(0, 255, 255)):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.truetype("arial.ttf", size=24)

    rgb_color = (int(color[2]), int(color[1]), int(color[0]))
    draw.text((10, max(0, y - 28)), text, font=font, fill=rgb_color, stroke_width=1)
    frame[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def save_busted_frame(frame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    fname = now.strftime("busted_%Y%m%d_%H%M%S.png")
    path = output_dir / fname

    shot = frame.copy()
    cv2.putText(
        shot,
        "BUSTED!",
        (25, 55),
        cv2.FONT_HERSHEY_DUPLEX,
        1.5,
        (0, 0, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        shot,
        stamp,
        (25, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), shot)
    return path


def main() -> None:
    args = parse_args()

    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_NAME)
    eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_NAME)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Nepodařilo se otevřít zdroj videa: {source}.")

    output_dir = Path(args.output_dir)

    had_eye_detection = False
    eyes_missing_since = None
    busted_triggered = False

    print("Program běží. Ukončení: stiskněte q v okně s videem.")

    while True:
        time.sleep(1.0 / args.fps)

        ok, frame = cap.read()
        if not ok:
            print("Konec streamu nebo chyba čtení snímku.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=args.scale_factor,
            minNeighbors=5,
            minSize=(100, 100),
        )

        face_detected = len(faces) > 0
        current_face_has_eyes = False

        for x, y, w, h in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)
            roi_gray = gray[y : y + h, x : x + w]
            roi_color = frame[y : y + h, x : x + w]

            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=args.scale_factor,
                minNeighbors=10,
                minSize=(25, 25),
            )

            if len(eyes) > 0:
                current_face_has_eyes = True

            for ex, ey, ew, eh in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

        now = time.time()

        if current_face_has_eyes:
            had_eye_detection = True
            eyes_missing_since = None
            busted_triggered = False
            state = "Oči detekovány"
            color = (0, 220, 0)
        else:
            if face_detected and had_eye_detection:
                if eyes_missing_since is None:
                    eyes_missing_since = now

                missing_for = now - eyes_missing_since
                state = f"Oči nedetekovány {missing_for:.1f}s"
                color = (0, 180, 255)

                if missing_for >= args.missing_seconds and not busted_triggered:
                    saved_path = save_busted_frame(frame, output_dir)
                    busted_triggered = True
                    state = f"BUSTED! Uloženo: {saved_path.name}"
                    color = (0, 0, 255)
                    print(f"[BUSTED] Screenshot uložen: {saved_path}")
            elif face_detected:
                eyes_missing_since = None
                state = "Obličej detekován, čekám na oči"
                color = (255, 200, 0)
            else:
                eyes_missing_since = None
                had_eye_detection = False
                state = "Obličej nedetekován"
                color = (180, 180, 180)

        put_overlay_text(frame, state, y=30, color=color)
        put_overlay_text(frame, "q = konec", y=60, color=(180, 180, 180))

        cv2.imshow("Eye monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
