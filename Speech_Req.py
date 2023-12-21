import speech_recognition as sr

# Functie om tekst naar spraak om te zetten
def text_to_speech(text):
    print("Computer zegt:", text)

# Functie om spraak naar tekst om te zetten
def speech_to_text():
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        print("Zeg iets...")
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        return text.lower()
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        print("Er is een fout opgetreden bij het verwerken van de spraakherkenning: {0}".format(e))
        return None

# Hoofdscript
def main():
    listening = False
    recorded_text = ""

    while True:
        if not listening:
            command = speech_to_text()

            if command:
                print("Je zei:", command)
                if "hallo computer" in command:
                    print("Ik luister nu. Zeg 'stop met luisteren' om te stoppen.")
                    listening = True
        else:
            input_text = speech_to_text()

            if input_text:
                print("Je zei:", input_text)
                recorded_text += input_text + " "

                if "stop met luisteren" in input_text:
                    print("Luisteren gestopt.")
                    listening = False
                    print("Opgenomen tekst:", recorded_text)
                    recorded_text = ""

if __name__ == "__main__":
    main()
