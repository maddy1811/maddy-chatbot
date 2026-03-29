import nltk
from nltk.stem.lancaster import LancasterStemmer
stemmer = LancasterStemmer()

import numpy as np
import random
import json
import pickle
import os

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense

nltk.download('punkt')

with open("intents.json") as file:
    data = json.load(file)

words = []
labels = []
docs_x = []
docs_y = []

# 🔹 Data processing (same as yours)
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        wrds = nltk.word_tokenize(pattern)
        words.extend(wrds)
        docs_x.append(wrds)
        docs_y.append(intent["tag"])

    if intent["tag"] not in labels:
        labels.append(intent["tag"])

words = [stemmer.stem(w.lower()) for w in words if w != "?"]
words = sorted(list(set(words)))

labels = sorted(labels)

# 🔥 If model exists → load
if os.path.exists("chatbot_model.h5"):
    model = load_model("chatbot_model.h5")
    words = pickle.load(open("words.pkl", "rb"))
    labels = pickle.load(open("labels.pkl", "rb"))

else:
    training = []
    output = []

    out_empty = [0 for _ in range(len(labels))]

    for x, doc in enumerate(docs_x):
        bag = []

        wrds = [stemmer.stem(w.lower()) for w in doc]

        for w in words:
            bag.append(1 if w in wrds else 0)

        output_row = out_empty[:]
        output_row[labels.index(docs_y[x])] = 1

        training.append(bag)
        output.append(output_row)

    training = np.array(training)
    output = np.array(output)

    # 🔥 MODEL (replacement of tflearn)
    model = Sequential()
    model.add(Dense(8, input_shape=(len(training[0]),), activation='relu'))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(len(output[0]), activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    model.fit(training, output, epochs=200, batch_size=8, verbose=1)

    model.save("chatbot_model.h5")

    pickle.dump(words, open("words.pkl", "wb"))
    pickle.dump(labels, open("labels.pkl", "wb"))

# 🔹 Chat function
def bag_of_words(s):
    bag = [0 for _ in range(len(words))]

    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.stem(word.lower()) for word in s_words]

    for se in s_words:
        for i, w in enumerate(words):
            if w == se:
                bag[i] = 1

    return np.array(bag)

# 🔹 Chat loop (YOU WERE MISSING THIS)
print("🤖 Bot is running (type 'quit' to stop)")

while True:
    inp = input("You: ")

    if inp.lower() == "quit":
        break

    results = model.predict(np.array([bag_of_words(inp)]), verbose=0)
    results_index = np.argmax(results)
    tag = labels[results_index]

    for tg in data["intents"]:
        if tg["tag"] == tag:
            responses = tg["responses"]

    print("Bot:", random.choice(responses))