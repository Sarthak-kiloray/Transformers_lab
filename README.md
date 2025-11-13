# 🧠 Introduction: Working with Transformer Models

This programming lab is to work on the fundamentals of **transformer models**, which are the foundational architecture behind modern **Large Language Models (LLMs)** such as _ChatGPT_, _Copilot_, and _Gemini_.

Transformers have revolutionized how computers process and understand language. They are used not only for text generation and translation but also for summarization, classification, question answering, and many other applications across language, vision, and audio.

---

## ⚙️ Running Models on Your Laptop

Training or running full LLMs (like ChatGPT) requires **GPUs** — specialized processors designed for parallel computation.

GPUs differ from the **CPU** (central processing unit) in your laptop because they can perform many small mathematical operations simultaneously, which is ideal for deep learning.

This project uses **smaller transformer models** that can run directly on a standard laptop CPU. These models are fast enough to provide hands-on experience while still demonstrating the key principles behind larger systems.

---

## 🧪 What the purpose of this project

In this project, I am performing below:

1.  **load and use pre-trained transformer models** from the [Hugging Face Transformers](https://huggingface.co/transformers) library.
2.  Experiment with **token prediction** and **semantic similarity**.
3.  Visualize and interpret model outputs to understand how predictions are made.
4.  See how the same underlying technology used in ChatGPT can be applied to small, focused tasks on your own computer.

---

# 1️⃣ Part 1 - Token prediction

At their core, transformer models are **token predictors**.

A _token_ is a small unit of text — often a word, subword, or character — depending on how the text is tokenized.

When a model like ChatGPT generates text, it doesn’t produce entire sentences at once. Instead, it repeatedly predicts **the next most likely token** given the sequence of tokens it has already seen.

For example, suppose we give the model the following input:

```
It's cloudy. I think I need an
```

The model computes the probability of all possible next tokens (like “umbrella”, “idea”, “explanation”, etc.) and chooses the one with the highest likelihood:

```
It's cloudy. I think I need an umbrella
```

Then it repeats the process — predicting the next token after that — until it completes a coherent sentence or paragraph.

This simple iterative prediction mechanism is the basis of how ChatGPT generates everything from essays to code.

---

### One token, many tokens

Let's start with the basics.

:dart:`Part1 #1` I have the function `complete_sentence()` that extends the `prompt` (the start of a sentence) with a `max_tokens` number of tokens, essentially producing a new sentence. The most important one for you is `generate_token()`, which given the beginning of a sentence, will produce the next token. Remember, a token can be a word, a punctuation marker or whitespace.

I will then be adjusting the number of `max_tokens` to see where the sentence goes with more tokens.

---

### Let's see

Next , we will run a basic token prediction mechanism and try to understand what it does.

:dart:`Part #2` **Changing the `prompt`** to a different sentence and see what it generates. Does the model complete the sentence the way you expected?

---

### Let's turn up the heat

One of the most import parameters when working with transformer models is the **temperature**. The temperature controls the amount of randomness used in predicting the next token. The higher the temperature, the more random the output appears. This model has a minimum temperature of `0.2` and a maximum temperature of `2.0`. Change the temperature value that is part of the function call on the last line of the script and see how the generated sentences differ.

:dart:`Part #3` What happens with a **high temperature**? At what temperature do the predictions still make sense?

:dart:`Part #4` Increasing randomness also causes the model to generate different results for the same input. Start with a low temperature and increase it. Run the same sentence three times at each temperature. Do you see the **variance in output**?

:dart:`Part #5` Next I will simulate the variance of outputs with different inputs. How does the temperature the token generation when you **change up the prompt**?

---

### Keeping it short

Another parameter in the `complete_sentence()` function. The `max_tokens` parameter simply tells the models how many models maximum should be generated. This is important because the more tokens it generates, the more expensive the operation. Therefore, in a production setting, choosing the right `max_tokens` value is critical to balance cost with user experience.

:dart:`Part #6` Reduce the `max_tokens` to something **very small** and see what the model does.

:dart:`Part #7` In line `60`, we artificially stop generating more tokens when we see a period marking the end of a sentence. Remove or comment out those two lines and see how the output differs.

---

### ... probably?

Whenever the next token is generated, it is the token that the model predicted with the highest probability. But there are many other words that may or may not have been close candidates.

❓`Part #8` Runing the script as it is. Do you see how the probabilities for some token candidates are pretty close in some cases? Will I also see that in other cases, there is a clear winner with a much higher probability than other candidates?

---

### Story telling

Let's take the previous example a bit further. So far, the model always chose the next token with the highest probability.

:dart:`Part #9` After I enter the prompt and other parameters, it will show 5 candidate tokens with their probabilities. Enter a number from `1` to `5` to select the candidate you would like to continue the sentence with. Is the model able to tell a coherent story?

Note that when you change what token is selected, it completely change the trajectory of any further tokens. The model always relies on the last token (while also taking the rest of the sentence into account).

---

## 2️⃣ Part 2 - From Text to Vectors: How Transformers “Think”

Transformer models don’t actually operate directly on words or text tokens — they operate in **vector space**.

When we give a model some text, the first thing it does is convert each token (for example, “cloudy”, “umbrella”, “idea”) into a list of numbers, called an **embedding vector**. Each vector represents the meaning of that token in a high-dimensional space — often hundreds or even thousands of dimensions.

You can think of this vector space like a **map**:

- Tokens that are similar in meaning (like _“cat”_ and _“kitten”_) are positioned **close together** in that space.
- Tokens that are unrelated (like _“carburetor”_ and _“philosophy”_) are **far apart**.

This is somewhat similar to how GPS coordinates work. On a map, two locations that are physically close to each other have similar latitude and longitude values.

In the same way, two words that have similar meanings will have **embedding vectors** with similar numerical coordinates. The distance (or angle) between two embedding vectors tells the model **how semantically related** those words are.

---

### 💡 Why This Matters

Understanding that transformers work in **vector space** explains why they can handle more than just text generation.  
The same mathematical structure lets them:

- Find **similar documents or sentences** (semantic search),
- Detect **duplicate issues** or related items (clustering),
- Analyze **sentiment** (positive vs. negative meaning), and
- Power **recommendation systems** or **code completion tools**.

Everything ultimately comes back to the geometry of these embedding vectors — the way meaning is represented and compared in high-dimensional space.

---

## ⌨️ Programming exercises - Embeddings

Now, let's see embeddings in action. Follow the instructions below and work on the highlighted exercises.
