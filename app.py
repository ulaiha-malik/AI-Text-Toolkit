from transformers import pipeline
import json

# -----------------------------
# Load Models
# -----------------------------
print("Loading AI models... Please wait.\n")

sentiment = pipeline("sentiment-analysis")

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

translator = pipeline(
    "translation_en_to_fr",
    model="Helsinki-NLP/opus-mt-en-fr"
)

qa = pipeline("question-answering")

print("All models loaded successfully!\n")


history = []


while True:

    try:

        print("\n==============================")
        print("       AI TEXT TOOLKIT")
        print("==============================")
        print("1. Sentiment Analysis")
        print("2. Summarization")
        print("3. Translation")
        print("4. Question Answering")
        print("5. Exit")

        choice = input("\nChoose an option: ")

       
        if choice == "1":

            text = input("\nEnter text: ")

            result = sentiment(text)

            print("\n===== RESULT =====")
            print("Sentiment :", result[0]["label"])
            print("Confidence:", round(result[0]["score"], 4))

            history.append({
                "task": "Sentiment Analysis",
                "input": text,
                "output": result[0]["label"],
                "confidence": round(result[0]["score"], 4)
            })

        # -------------------------
        # Summarization
        # -------------------------
        elif choice == "2":

            text = input("\nEnter a long paragraph:\n")

            summary = summarizer(
                text,
                max_length=60,
                min_length=20,
                do_sample=False
            )

            print("\n===== SUMMARY =====")
            print(summary[0]["summary_text"])

            history.append({
                "task": "Summarization",
                "input": text,
                "output": summary[0]["summary_text"]
            })

        # -------------------------
        # Translation
        # -------------------------
        elif choice == "3":

            text = input("\nEnter English text: ")

            translated = translator(text)

            print("\n===== TRANSLATION =====")
            print(translated[0]["translation_text"])

            history.append({
                "task": "Translation",
                "input": text,
                "output": translated[0]["translation_text"]
            })

        # -------------------------
        # Question Answering
        # -------------------------
        elif choice == "4":

            context = input("\nEnter context:\n")

            question = input("\nEnter question: ")

            answer = qa(
                question=question,
                context=context
            )

            print("\n===== ANSWER =====")
            print("Answer     :", answer["answer"])
            print("Confidence :", round(answer["score"], 4))

            history.append({
                "task": "Question Answering",
                "context": context,
                "question": question,
                "answer": answer["answer"],
                "confidence": round(answer["score"], 4)
            })

        # -------------------------
        # Exit
        # -------------------------
        elif choice == "5":

            print("\nThank you for using AI Text Toolkit!")
            break

        # -------------------------
        # Invalid Choice
        # -------------------------
        else:

            print("\nInvalid choice! Please select a valid option.")
            continue

        # -------------------------
        # Save History to JSON
        # -------------------------
        with open("history.json", "w") as file:
            json.dump(history, file, indent=4)

        print("\nHistory saved successfully!")

    # -----------------------------
    # Error Handling
    # -----------------------------
    except Exception as e:

        print("\nSomething went wrong!")
        print("Error:", e)

    # -----------------------------
    # Retry Option
    # -----------------------------
    again = input("\nDo you want to perform another task? (y/n): ")

    if again.lower() != "y":
        print("\nGoodbye!")
        break