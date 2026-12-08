Four Ways to Generate: Exploring MAE, VAE, Diffusion, and RAG
Generative AI — Assignment 04 | Fall 2026

What happens when we explore four different generative AI approaches in one project?

For this assignment, we built a system combining Masked Autoencoders (MAE), Variational Autoencoders (VAE), Denoising Diffusion Probabilistic Models (DDPM), and Retrieval-Augmented Generation (RAG).

Each approach solves a different problem. From reconstructing satellite images and generating Urdu characters to answering biomedical research questions, this project gave us an opportunity to understand how different generative models work in practice.

The project was developed by Ahmad Abdullah and Musfira Umar.

Project Overview
The assignment was divided into four parts:

Part A — MAE: Learning visual representations by masking and reconstructing EuroSAT satellite images.

Part B — VAE: Learning a latent representation of handwritten Urdu characters and generating new samples.

Part C — Diffusion: Generating requested Urdu characters through a denoising diffusion process.

Part D — RAG: Answering biomedical research questions using retrieved PubMed abstracts and a language model.

We also integrated all four parts into a single interactive application with separate tabs.

Part A: Masked Autoencoder on EuroSAT
The first part focused on Masked Autoencoders.

An MAE learns image representations by hiding portions of an input image and training an encoder-decoder architecture to reconstruct the missing information.

For this task, we used the EuroSAT RGB dataset, which contains satellite images belonging to 10 land-use and land-cover classes.

Dataset
Training images: 16,200

Test images: 5,400

Image dimensions: 64 × 64 × 3

Number of classes: 10

Labelled images used for few-label classification: 160

Implementation
The images were divided into patches, and a portion of these patches was masked before being passed to the encoder.

The decoder then reconstructed the missing patches.

After pretraining, the encoder was used for a few-label classification task. Only 160 labelled training images were used to train a linear classifier.

This part helped us explore how self-supervised learning can learn useful image representations without requiring labels for the entire training dataset.

Visual results: The reconstruction images and classification results demonstrate how the model learns visual patterns from satellite imagery.

[Insert MAE reconstruction and classification screenshots here.]

Part B: Variational Autoencoder on UHaT
The second part explored Variational Autoencoders (VAEs) using the UHaT Urdu handwritten character dataset.

Unlike a basic autoencoder, a VAE learns a probabilistic latent representation. It encodes an input into a mean and log-variance, samples a latent vector, and uses a decoder to reconstruct the original input.

This makes it possible to generate new character images by sampling from the learned latent space.

Dataset
Training images: 28,328

Test images: 4,747

Image dimensions: 28 × 28

Character classes: 40

Implementation
We implemented a VAE with a latent dimension of 16.

The training objective combined two components:

Reconstruction Loss: Measures how closely the reconstructed image matches the original image.

KL Divergence: Regularizes the latent distribution towards a standard normal distribution.

The total loss is:

[
L = L_{\text{reconstruction}} + L_{\text{KL}}
]

Results
The model was trained for 30 epochs.

Metric	Result
Parameters	220,385
Training time	783 seconds
Final training loss	130.20 nats/image
Reconstruction component	104.94
KL component	25.26
Test negative ELBO	130.66
Test reconstruction loss	105.62
Test KL divergence	25.04
The implementation also included correctness checks for the KL divergence and output dimensions.

We generated several visualizations, including reconstruction comparisons, randomly generated samples, and latent-space interpolations.

These visualizations helped us understand how the VAE represents handwritten characters and generates new examples.


Part C: Diffusion Model for Urdu Character Generation
The third part focused on Denoising Diffusion Probabilistic Models (DDPM).

Diffusion models generate images by learning to reverse a gradual noising process.

During training, noise is added to images over multiple timesteps. The model learns to predict this noise so that it can gradually recover a clean image from random noise.

For this task, we implemented a diffusion model to generate a requested Urdu character.

Implementation
The model used a U-Net architecture.

The configuration included:

Image size: 28 × 28

Input channels: 1

Output channels: 1

U-Net channel sizes: 32, 64, and 128

The images were normalized to the range [-1, 1] before training.

At generation time, the model starts with random noise and repeatedly denoises it to produce a character image.

The generated output is conditioned on the requested character class.

Evaluation
We also conducted a blind human evaluation involving 40 character classes.

Two members independently evaluated the generated character samples. Their responses were recorded to measure correctness and agreement.

This part was particularly interesting because generating a visually plausible character is not necessarily the same as generating the correct requested character.


Part D: Retrieval-Augmented Generation for Biomedical Research
The fourth part explored Retrieval-Augmented Generation (RAG) using the BioASQ dataset.

Language models can generate fluent answers, but they may produce unsupported information. RAG addresses this limitation by retrieving relevant documents and providing them to the language model as context.

Our system retrieves relevant biomedical abstracts from a local index and uses them to generate answers to research questions.

Dataset and Indexing
The project used:

40,181 biomedical abstracts

79,332 text chunks

707 test questions

The abstracts were divided into smaller chunks to make retrieval more effective.

We used sentence-transformers/all-MiniLM-L6-v2 to generate embeddings and constructed a vector-based retrieval index.

The retrieved passages were then provided to Qwen2.5-1.5B-Instruct for answer generation.

Retrieval Results
We evaluated retrieval using Hit@k, Recall@k, and Mean Reciprocal Rank (MRR).

Metric	Result
Hit@1	0.6223
Hit@5	0.8161
Hit@10	0.8614
Recall@1	0.6223
Recall@5	0.5863
Recall@10	0.6024
MRR@10	0.7061
Out of 707 test questions, 98 had no relevant abstract among the top 10 retrieved results.

These results helped us understand how retrieval quality affects the answers generated by the language model.

Answer Generation Results
We generated answers for the first 100 test questions using the top five retrieved chunks.

The generation process used greedy decoding, with a maximum of 256 new tokens.

The system was instructed to answer using only the retrieved passages and provide citations for supporting information. If the retrieved context did not contain the answer, it was instructed to respond that it did not know based on the provided passages.

Metric	Result
ROUGE-L	0.1845
Citation precision	72.55%
Correctly supported citations	74 of 102
I don't know rate	5%
Answers without citations	21 of 100
Citation precision was calculated using distinct cited passage numbers. Answers without citations were excluded from this calculation.

Human Evaluation
We also evaluated 20 answers manually.

Evaluation	Member 1	Member 2
Supported answers	8/20	10/20
Correct answers	11/20	11/20
The human evaluation provided another perspective beyond automatic metrics and helped us examine whether generated answers were actually supported by the retrieved biomedical information.

Important: This application is intended for educational and research purposes only. It is not a medical advice system and should not be used for medical decisions.


Bringing Everything Together: Interactive Application
After implementing the four approaches separately, we integrated them into one application using Gradio.

The application contains four tabs:

MAE: Explore satellite image masking and reconstruction.

VAE: Generate and visualize handwritten Urdu characters.

Diffusion: Generate a requested Urdu character.

RAG: Ask biomedical research questions and view answers with retrieved references.

This made it possible to interact with all four approaches through a single interface rather than running separate scripts.

![alt text](vae_16.png) ![alt text](vae_morph.png) ![alt text](diffusion.png) ![alt text](rag.png) ![alt text](mae.png)


Challenges and What We Learned
Working on four different generative approaches introduced several challenges.

Working with different datasets: Each part involved a different data format, image size, or text-processing requirement. Handling these differences required separate preprocessing pipelines.

Understanding latent representations: The VAE helped us understand how probabilistic latent spaces can be used for image generation.

Diffusion training and sampling: Implementing the forward noising and reverse denoising processes provided practical experience with diffusion models.

Retrieval quality: The RAG results showed that generating a good answer depends heavily on retrieving relevant information. A language model cannot reliably answer from evidence that was never retrieved.

Evaluation: We learned that different models require different evaluation methods. Image reconstruction, character recognition, retrieval metrics, citation precision, and human evaluation each measure different aspects of model performance.

Conclusion
This assignment brought together four important approaches in generative AI: MAE, VAE, Diffusion, and RAG.

Although they work differently, each demonstrates an important idea:

MAE learns useful visual representations through reconstruction.

VAE learns probabilistic latent spaces for generation.

Diffusion models generate images through iterative denoising.

RAG combines information retrieval with language generation.

Building these approaches and integrating them into one application gave us practical experience with model implementation, training, evaluation, and deployment.

More importantly, it helped us understand that generative AI is not a single technique. Different approaches solve different problems, and choosing the right one depends on the task.

Project Information
Assignment: Generative AI — Assignment 04, Fall 2026

Authors:

Ahmad Abdullah 

Musfira Umar 

GitHub Repository: https://github.com/musfiraumar/MAE-VAE-DDPM-RAG

Hugging Face — Trained Weights and Index:
https://huggingface.co/Musfirah-umar/MAE-VAE-DDPM-RAG

LinkedIn Post:
https://lnkd.in/p/dXimU3EJ

Built as an educational project exploring four different approaches to generative AI.

Disclaimer: The biomedical RAG component is for educational use only and does not provide medical advice.

