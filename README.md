# FilterFormer Demo

![FilterFormer Model](https://raw.githubusercontent.com/AnastasisKratsios/Filterformer_Demo/main/Plots/Model.png)

This repository contains a small PyTorch demo inspired by the paper

> Horvath, B., Kratsios, A., Limmer, Y., Yang, X.  
> *Transformers Can Solve Non-Linear and Non-Markovian Filtering Problems in Continuous Time For Conditionally Gaussian Signals* (2023).

The goal of this demo is **not** to reproduce the full continuous-time theory of the paper, but rather to implement a simple **discrete-time FilterFormer-style model** aligned with the synthetic data pipeline in `Demo_Datagenerator.ipynb`.

---

## Files

### `Demo_Datagenerator.ipynb`
This notebook generates the synthetic filtering dataset used in the demo.

It builds:
- sequence inputs of the form
  $
  (t_m,\text{context window})
  $
- sequence targets of the form
  $
  (\mu_m,\Sigma_m)
  $
  at each time step.

This is the data source used by the training notebook.

### `FilterFormer_Demo__TrainingLoop.ipynb`
This notebook contains the training and evaluation code for the discrete-time FilterFormer demo.

In particular, it:
- loads data from `Demo_Datagenerator.ipynb`
- constructs a **demo-aligned FilterFormer**
- trains on `seq_inputs` and `seq_targets`
- predicts
  $
  (\mu_m,\Sigma_m)
  $
  across the time grid
- reports sequence-level losses and plots predictions

---

## Model summary

The implemented model is a **discrete-time, causal FilterFormer-style architecture**. It is designed to match the demo dataset interface rather than the full continuous-time formulation of the paper.

At each time step, the model performs:

1. **Similarity scoring** against a learned collection of reference windows  
2. **Positional encoding** on a **coarser time sub-grid**
3. **Pathwise attention** combining similarity and positional features
4. **MLP trunk**
5. **Geometric attention output**, producing a Gaussian prediction through
   $
   (\mu_m,\Sigma_m)
   $

So the final model maps an observed sequence to a sequence of Gaussian summaries over time.

---

## Important implementation note

This implementation is a **discrete demo adaptation** of the ideas in the paper. In particular:

- it acts on a **fixed discrete time grid**
- it uses the notebook’s sequence representation
  $
  (t_m,\text{context window})
  $
  rather than raw continuous paths
- the positional encoding is evaluated on a **coarser sub-grid**
- the final output is specialized to the **scalar Gaussian filtering target**
  $
  (\mu_m,\Sigma_m)
  $

Thus, this code should be viewed as a **paper-inspired demo implementation**, not as a full reproduction of the theoretical model in the article.

---

## How to run

1. Open `Demo_Datagenerator.ipynb` and make sure the dataset-building cells run successfully.
2. Open `FilterFormer_Demo__TrainingLoop.ipynb`.
3. Run the notebook from top to bottom.
4. The training notebook will call the data generator, build the dataset, train the model, and evaluate the predictions.

---

## Reference

If you use or discuss this demo, please cite the following paper:

```bibtex
@article{horvath2023transformers,
  title={Transformers Can Solve Non-Linear and Non-Markovian Filtering Problems in Continuous Time For Conditionally Gaussian Signals},
  author={Horvath, Blanka and Kratsios, Anastasis and Limmer, Yannick and Yang, Xuwei},
  year={2023}
}