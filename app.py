import train_model


def main():
    print("Spam Email Classifier")
    print("Type an email message and press Enter")
    message = input("Email: ").strip()

    if not message:
        print("Please enter a message.")
        return

    label, confidence = train_model.predict_message(message)
    print(f"Result: {label} ({confidence:.2%} confidence)")


if __name__ == "__main__":
    main()
