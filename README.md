# Denoising Diffusion Probabilistic Models

This repository brings an implementation of the [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) paper. The idea behind it is that you have your image $x_0$ and add independent standart gaussian noise over and over:
$$
    x_i = \sqrt{1-\beta_i} x_{i-1} + \sqrt{beta_i} \epsilon         \\

    \epsilon \sim \mathcal{N}(0,1)
$$
The model then understands how the transition between noised images works and learns **how to remove noise from the noised images**. After it is trained, we then sample $x_T \sim \mathcal{N}(0,1)$ and even though it didn't came from any image, the models removes the noise based on what it learned from previous samples of the dataset and returns a brand new generated sample

## Dependences
The only requirement for this project is for you to have the `uv` package controller installed. If you don't, you can install it in the official page: [click here](https://docs.astral.sh/uv/)

## Setup the project
### Installing dependences
To setup the project, you just need to run the following command
```
make setup
```

This command syncs the project dependences using the `uv` package controller and installs the `torch` and `torchvision` packages based on your GPU (That means, if you have a NVIDEA GPU, it will install CUDA related packages, if you have AMD: ROCm related, if you have none, just the standart cpu packages)

### Configuration File
The project is built around the [configuration file](config/project.yaml). It dictates how the project behaves in training, generation and evaluation.

```yaml
experiment:
  name:                         # Name of the experiment. Used to identify the run, name its output directory, and distinguish it in logs.
  seed:                         # Random seed used to ensure reproducibility across runs by controlling random number generation.
  output_dir:                   # Root directory where all experiment outputs are stored, including model checkpoints, generated samples, logs, and configuration copies.

  samples_dir_name:             # Name of the subdirectory used to store generated images and sample visualizations.
  checkpoints_dir_name:         # Name of the subdirectory used to store model checkpoints during training.
  loss_dir_name:                # Name of the subdirectory used to store training loss history and related metrics.

data:
  root:                         # Root directory where the dataset is stored. If the dataset is not available, it can be downloaded to this location.
  image_size:                   # Spatial resolution of the input images. Images are expected to have this height and width.
  image_channels:               # Number of channels in each input image (e.g., 3 for RGB images and 1 for grayscale images).
  download:                     # Whether to automatically download the dataset if it is not already available in the specified root directory.
  num_workers:                  # Number of subprocesses used for loading data. Increasing this value can improve data loading throughput, but also increases CPU and memory usage.

diffusion:
  T:                            # Total number of diffusion timesteps. Determines how many steps are used to gradually add noise during the forward process and remove it during sampling.
  beta_start:                   # Initial noise variance (beta) at the beginning of the forward diffusion process. Controls how much noise is introduced in the first timestep.
  beta_end:                     # Final noise variance (beta) at the end of the forward diffusion process. Together with beta_start, defines the noise schedule used across all timesteps.

model:
  base_channels:                # Number of feature channels used in the first U-Net resolution. Controls the model's initial width and has a significant impact on its parameter count and computational requirements.
  channel_mult:                 # Multipliers applied to base_channels at each U-Net resolution level. Determines how the number of feature channels grows as spatial resolution decreases.
  num_res_blocks:               # Number of residual blocks used at each U-Net resolution level. Increasing this value provides additional model capacity at the cost of computation and memory.
  dropout:                      # Dropout probability applied within the network. Helps reduce overfitting by randomly disabling activations during training.
  time_embed_dim:               # Dimensionality of the timestep embedding. This embedding provides the network with information about the current diffusion timestep, allowing it to adapt its noise prediction accordingly.

training:
  batch_size:                   # Number of images processed together in a single training iteration. Larger batches generally require more GPU memory; reduce this value if you encounter out-of-memory errors.
  shuffle:                      # Whether to randomly shuffle the dataset before each epoch. Helps prevent the model from learning patterns related to the order of training samples.
  lr:                           # Learning rate used by the optimizer. Controls the magnitude of parameter updates during training and strongly influences training stability and convergence.
  grad_clip:                    # Maximum allowed gradient norm. Gradients exceeding this threshold are scaled down to prevent excessively large updates and improve training stability.
  num_steps:                    # Total number of optimization steps to perform during training. Increasing this value allows more training but also increases computational cost.
  checkpoint_every:             # Interval, in training steps, between checkpoint saves. Regular checkpoints allow training to be resumed and protect against losing progress.

logging:
  log_every:                    # Interval, in training steps, between log updates. Determines how frequently training metrics, such as the loss, are recorded.
  sample_every:                 # Interval, in training steps, between image generation runs. Generated samples provide a qualitative way to evaluate model performance, since the training loss alone does not necessarily indicate image quality.
  num_samples:                  # Number of images generated during each sampling evaluation. These images are saved for visual inspection of the model's progress.
  show_steps_every:             # Interval, in training steps, between progress updates indicating the current training step. Useful for monitoring long-running training sessions.
```

## The Commands
The project structure is built around **commands**. There are three in total each with its own arguments and expected behavior.

### Training Command
This command is used to start the model's training process. If, for some reason, you stopped a previous training loop and want to start it again, **if you have its checkpoint saved**, you can pass its path in the `checkpoint` argument. If you don't send any, the training process starts all over again

```bash
uv run main.py training --checkpoint=CHECKPOINT_PATH
```

### Generate Command
Given a trained model (represented by a **torch checkpoint**), it generates a given amount of images based on the passed model

```bash
uv run main.py generate --checkpoint=CHECKPOINT_PATH --amount=NUMBER
```

The `checkpoint` argument is required. The `amount` argument is optional and its default value is set to $5$. The samples are stored inside `output/<experiment.name>/samples`.

### Evaluation Command
Given a trained model, it generates evaluation metrics fotr that model. This command is not working yet and it is still in development
```bash
uv run main.py evaluation --checkpoint=CHECKPOINT_PATH
```

## Results
After training the model for $200$ epochs on the [CIFAR10 Dataset](https://cave.cs.toronto.edu/kriz/cifar.html), and running it for approximatly $18h$, I executed the `generate` command and obtained some pretty good results.

<a href="https://imgbb.com/"><img src="https://i.ibb.co/qMcV5vSG/20261118-233527-002.png" width="100" alt="20261118 233527 002" border="0"></a>
<a href="https://imgbb.com/"><img src="https://i.ibb.co/FLP2DNsq/20261118-233820-002.png" width="100" alt="20261118 233820 002" border="0"></a>
<a href="https://imgbb.com/"><img src="https://i.ibb.co/DD8G8fBc/20261118-234700-000.png" width="100" alt="20261118 234700 000" border="0"></a>
<a href="https://imgbb.com/"><img src="https://i.ibb.co/qY95djHw/20261118-234700-002.png" width="100" alt="20261118 234700 002" border="0"></a>
