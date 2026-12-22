How to Build a Neural Network
===============================

adnn provides a comprehensive set of neural network modules through the ``adnn.nn`` package. These modules are building blocks for creating and training neural networks.

This section provides a step-by-step guide on how to build, train, and evaluate a complete neural network using adnn. We will use **MNIST handwritten digit recognition** as an example to demonstrate the entire process from data preparation to model evaluation.

Step 1: Data Preparation
------------------------

Before building a neural network, you need to prepare your dataset. adnn provides the ``Dataset`` and ``DataLoader`` interfaces for data loading and processing.

Understanding Dataset
~~~~~~~~~~~~~~~~~~~~~

``Dataset`` is an abstract base class used to represent a dataset. It defines two core methods that subclasses must implement:

- ``__len__()``: Returns the number of samples in the dataset
- ``__getitem__(idx)``: Returns a sample based on the index

**Why use Dataset?**

The Dataset abstraction provides a unified interface for accessing data, allowing the training loop to handle different data sources (images, text, audio, etc.) in the same way. It also enables lazy loading, where data is only loaded into memory when needed.

**Using Built-in Datasets vs. Custom Datasets**

adnn provides built-in datasets for common tasks. For computer vision tasks, you can use datasets from ``adnn.vision.datasets``:

.. code-block:: python

    from adnn.vision.datasets import MNIST

    # Use adnn's built-in MNIST dataset
    train_dataset = MNIST(root='./data', train=True, transform=transform)

If you need to use your own data, you can create a custom dataset by inheriting from ``Dataset``:

.. code-block:: python

    from adnn.utils.data import Dataset
    import adnn

    class MyCustomDataset(Dataset):
        """Example of a custom dataset for structured data"""
        
        def __init__(self, data_path):
            # Load your data here
            self.data = adnn.load(data_path)  # Example: load from file
            self.labels = adnn.load_labels(data_path)
        
        def __len__(self):
            """Return the total number of samples"""
            return len(self.data)
        
        def __getitem__(self, idx):
            """Return a single sample (data, label)"""
            return self.data[idx], self.labels[idx]

**In this tutorial**, we use adnn's built-in MNIST dataset, which automatically downloads and manages the data for us.

Data Transformation with Transforms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``transforms`` is used for data preprocessing and augmentation. You can compose multiple transformations using ``transforms.Compose``:

.. code-block:: python

    from adnn.vision import transforms

    # Define data transformations
    transform = transforms.Compose([
        transforms.ToTensor(),           # Convert image to tensor
        transforms.Normalize((0.1307,), (0.3081,))  # Normalize with mean and std
    ])

**Key Concepts:**

- ``ToTensor()``: Converts PIL Image or numpy array to tensor and scales pixel values from [0, 255] to [0.0, 1.0]. This normalization is important because neural networks work best with small input values (typically 0-1 or -1 to 1).

- ``Normalize(mean, std)``: Normalizes tensor with mean and standard deviation: ``output = (input - mean) / std``. For MNIST, the values (0.1307, 0.3081) are pre-computed statistics of the dataset. Normalization helps the network learn faster by ensuring all features are on a similar scale.

Loading MNIST Dataset
~~~~~~~~~~~~~~~~~~~~~

**Data Root Directory Management**

To simplify data storage location management, adnn provides the ``get_data_root()`` utility function to get the project's data root directory:

.. code-block:: python

    from adnn.utils import get_data_root
    
    # Get the data root directory path
    data_root = get_data_root()
    print(f"Data root: {data_root}")
    # Example output: D:\\code\\adnn\\data

This function automatically locates the ``data`` folder under the project root directory, avoiding the need to manually specify paths in different environments.

**Loading the Dataset**

.. code-block:: python

    from adnn.utils import get_data_root
    
    # Load training and test datasets
    train_dataset = MNIST(
        root=get_data_root(),  # Use utility function to get data root
        train=True,            # True for training set, False for test set
        transform=transform    # Data transformation to apply
    )
    
    test_dataset = MNIST(
        root=get_data_root(),
        train=False,
        transform=transform
    )
    
    print(f"Training set size: {len(train_dataset)}")
    print(f"Test set size: {len(test_dataset)}")

Using DataLoader for Batch Processing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``DataLoader`` is used for batch loading of data, supporting data shuffling and automatic batching:

.. code-block:: python

    from adnn.utils.data import DataLoader

    # Create DataLoader for training
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=100,     # Number of samples per batch
        shuffle=True        # Shuffle data at every epoch
    )
    
    # Create DataLoader for testing
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,       # Process one sample at a time for testing
        shuffle=False       # No need to shuffle test data
    )

**Why use DataLoader and batch training?**

Training on batches (mini-batches) instead of single samples offers several advantages:

1. **Computational Efficiency**: Processing multiple samples together allows for better utilization of hardware (CPU/GPU) through vectorized operations.

2. **Memory Efficiency**: You don't need to load the entire dataset into memory at once. DataLoader loads batches on-demand.

3. **More Stable Gradients**: Gradients computed from a batch are less noisy than those from a single sample, leading to more stable training.

4. **Generalization**: Batch training with shuffling helps the model generalize better by seeing data in different orders each epoch.

**Key Parameters:**

- ``dataset``: The dataset to load data from
- ``batch_size``: How many samples per batch to load. Common values are 32, 64, 128, or 256. Larger batches give more stable gradients but require more memory.
- ``shuffle``: Set to True to have the data reshuffled at every epoch. This prevents the model from learning the order of data and improves generalization.

Step 2: Building the Neural Network
-----------------------------------

Neural networks in adnn are built by inheriting from ``nn.Module`` and implementing the ``forward`` method.

Understanding nn.Module
~~~~~~~~~~~~~~~~~~~~~~~

``nn.Module`` is the base class for all neural network modules. It provides:

- **Parameter Management**: Automatically tracks learnable parameters (weights and biases)
- **Submodule Management**: Supports nested modules, allowing complex architectures
- **Device Management**: Supports CPU/GPU execution with simple ``.to('cuda')`` calls
- **Training/Evaluation Modes**: ``train()`` and ``eval()`` methods control behaviors like dropout

Defining the Network Architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For MNIST classification, we'll build a simple feedforward neural network:

.. code-block:: python

    import adnn.nn as nn
    import adnn.optim as opt

    class Classifier(nn.Module):
        """
        MNIST Handwritten Digit Classifier
        
        Network Architecture:
        - Input Layer: 784 neurons (28x28 pixels flattened)
        - Hidden Layer: 200 neurons with ReLU activation
        - Output Layer: 10 neurons (for digits 0-9)
        """
        def __init__(self):
            super().__init__()
            
            # Define network layers using Sequential container
            self.model = nn.Sequential(
                nn.Flatten(),           # Flatten (1, 28, 28) to (1, 784)
                nn.Linear(784, 200),    # Input to hidden layer
                nn.ReLU(),              # Activation function
                nn.Linear(200, 10)      # Hidden to output layer
            )
            
            # Define loss function for multi-class classification
            self.loss_func = nn.CrossEntropyLoss()
            
            # Define optimizer with Adam algorithm
            self.optimizer = opt.Adam(
                self.parameters(),      # Parameters to optimize
                lr=0.001,               # Learning rate
                betas=(0.9, 0.999),     # Coefficients for running averages
                weight_decay=0.0001     # L2 regularization
            )
        
        def forward(self, inputs):
            """
            Forward pass
            
            Args:
                inputs: Tensor of shape (batch_size, 1, 28, 28)
            
            Returns:
                Tensor of shape (batch_size, 10) - unnormalized logits
            """
            return self.model(inputs)

**Understanding Each Component:**

1. **nn.Sequential**: A container that executes modules in sequence. It's like a pipeline where data flows from the first layer to the last. This simplifies the forward pass definition.

2. **nn.Flatten**: Flattens the input tensor from (batch, 1, 28, 28) to (batch, 784). MNIST images are 28x28 pixels, but neural networks expect a 1D vector as input. Flatten reshapes the data without changing its values.

3. **nn.Linear**: A fully connected (dense) layer that applies the transformation ``y = xW^T + b``, where W is the weight matrix and b is the bias vector. 
   - ``nn.Linear(784, 200)`` means 784 inputs (flattened image) → 200 outputs (hidden neurons)
   - The network learns the optimal weights during training

4. **nn.ReLU (Activation Function)**: Rectified Linear Unit applies ``f(x) = max(0, x)``. Activation functions introduce non-linearity, allowing the network to learn complex patterns. Without activation functions, multiple linear layers would collapse into a single linear transformation.

5. **nn.CrossEntropyLoss**: The loss function measures how wrong the model's predictions are. Cross-entropy is ideal for multi-class classification because:
   - It penalizes confident wrong predictions heavily
   - It works directly with raw model outputs (logits), no need for softmax
   - It combines LogSoftmax and Negative Log-Likelihood for numerical stability

6. **Adam Optimizer**: Adam (Adaptive Moment Estimation) is an optimization algorithm that:
   - Adapts the learning rate for each parameter individually
   - Uses momentum to accelerate convergence
   - Combines the benefits of AdaGrad and RMSProp
   - The learning rate (lr=0.001) controls how big each update step is

Step 3: Training the Network
----------------------------

Training involves iterating over the dataset multiple times (epochs), computing predictions, calculating loss, and updating parameters.

How Parameters Learn: The Core Mechanism
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neural networks learn by iteratively adjusting their parameters (weights and biases) to minimize the loss function. Here's how it works:

1. **Forward Pass**: Input data flows through the network, producing predictions
2. **Loss Calculation**: Compare predictions with true labels to compute error
3. **Backward Pass (Backpropagation)**: Calculate gradients - how much each parameter contributed to the error
4. **Parameter Update**: Adjust parameters in the direction that reduces loss

This process repeats for thousands or millions of iterations until the model converges.

Training Step Implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    class Classifier(nn.Module):
        # ... __init__ and forward methods from above ...
        
        def train_step(self, inputs, targets):
            """
            Execute one training step
            
            Args:
                inputs: Batch of images, shape (batch_size, 1, 28, 28)
                targets: Batch of labels, shape (batch_size,)
            
            Returns:
                loss: Scalar loss value
            """
            # Forward pass: compute predictions
            outputs = self.forward(inputs)
            
            # Compute loss
            loss = self.loss_func(outputs, targets)
            
            # Backward pass: compute gradients
            self.optimizer.zero_grad(True)  # Clear previous gradients
            loss.backward()                  # Compute gradients
            
            # Update parameters
            self.optimizer.step()
            
            return loss

**Detailed Explanation of Each Step:**

1. **Forward Pass**: The input batch (100 images) goes through the network:
   - Flatten: (100, 1, 28, 28) → (100, 784)
   - Linear + ReLU: (100, 784) → (100, 200)
   - Linear: (100, 200) → (100, 10) - raw scores for each digit

2. **Loss Computation**: CrossEntropyLoss compares the predicted scores with the true labels. It produces a single number representing "how wrong" the predictions are.

3. **zero_grad(True)**: Clears gradients from the previous iteration. Gradients accumulate by default, so we must clear them before computing new ones.

4. **backward()**: Computes gradients of the loss with respect to all parameters using the chain rule of calculus. This tells us which direction to adjust each parameter to reduce loss.

5. **optimizer.step()**: Updates all parameters using the computed gradients. The optimizer applies the learning rate and any momentum/adaptive scaling.

Complete Training Loop
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Create model instance
    model = Classifier()
    
    # Training configuration
    epochs = 3
    
    # Training loop
    for epoch in range(epochs):
        model.train()  # Set model to training mode
        epoch_loss = 0.0
        num_batches = len(train_loader)
        
        # Iterate over batches
        for batch_idx, batch in enumerate(train_loader):
            img_tensors, target_tensors = batch
            
            # Execute training step
            loss = model.train_step(img_tensors, target_tensors)
            epoch_loss += loss.item()
            
            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/{epochs}, '
                      f'Batch {batch_idx}/{num_batches}, '
                      f'Loss: {loss.item():.4f}')
        
        # Calculate average loss for the epoch
        avg_loss = epoch_loss / num_batches
        print(f'Epoch {epoch+1}/{epochs} completed, Average Loss: {avg_loss:.4f}')

**Training Process Explained:**

An **epoch** is one complete pass through the entire training dataset. With 60,000 training images and a batch size of 100, we have 600 batches per epoch.

The **loss value** should decrease over time:
- High loss (2.0+) = model is guessing randomly
- Medium loss (0.5-1.0) = model is learning but still makes mistakes
- Low loss (0.1-0.3) = model is confident and mostly correct

Step 4: Evaluation and Inference
--------------------------------

After training, evaluate the model on the test set to measure its generalization performance.

Understanding Accuracy and Model Performance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**What is Accuracy?**

Accuracy is the percentage of correctly classified samples out of all samples. For MNIST with 10,000 test images, if the model correctly classifies 9,500, the accuracy is 95%.

**Factors Affecting Accuracy:**

1. **Model Architecture**: More layers/neurons can learn complex patterns but may overfit
2. **Training Duration**: Too few epochs = underfitting; too many = overfitting
3. **Learning Rate**: Too high = unstable training; too low = slow convergence
4. **Data Quality**: Clean, well-labeled data produces better models
5. **Regularization**: Techniques like weight_decay prevent overfitting
6. **Data Augmentation**: Transformations during training improve generalization

**Overfitting vs. Underfitting:**

- **Underfitting**: Training accuracy is low. The model is too simple or hasn't trained long enough.
- **Overfitting**: Training accuracy is high but test accuracy is low. The model memorized training data instead of learning general patterns.
- **Good Fit**: Both training and test accuracy are high and close to each other.

Evaluation Method
~~~~~~~~~~~~~~~~~

.. code-block:: python

    class Classifier(nn.Module):
        # ... previous methods ...
        
        def evaluate(self, dataloader):
            """
            Evaluate model performance
            
            Args:
                dataloader: DataLoader providing test data
            
            Returns:
                accuracy: Classification accuracy (0-1)
                avg_loss: Average loss over the dataset
            """
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in dataloader:
                img_tensors, target_tensors = batch
                
                # Forward pass
                outputs = self.forward(img_tensors)
                
                # Compute loss
                loss = self.loss_func(outputs, target_tensors)
                total_loss += loss.item()
                
                # Compute accuracy
                predicted = outputs.argmax(dim=1)  # Get predicted class
                total += target_tensors.size(0)
                correct += (predicted == target_tensors).sum().item()
            
            accuracy = correct / total
            avg_loss = total_loss / len(dataloader)
            return accuracy, avg_loss

**How Accuracy is Calculated:**

1. **outputs.argmax(dim=1)**: For each sample, find the index of the highest score. This index is the predicted digit (0-9).

2. **Compare with targets**: Check if ``predicted == target_tensors`` to get a boolean tensor of correct/incorrect predictions.

3. **Sum and divide**: Count correct predictions and divide by total samples to get accuracy.

Running Evaluation
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Set model to evaluation mode
    model.eval()
    
    # Evaluate on test set
    test_accuracy, test_loss = model.evaluate(test_loader)
    print(f'Test Accuracy: {test_accuracy:.4f}')
    print(f'Test Loss: {test_loss:.4f}')

**Key Points:**

- ``model.eval()``: Sets the model to evaluation mode. This disables dropout (if used) and batch normalization updates. It's crucial for consistent evaluation results.

- **Test vs. Training Performance**: Test accuracy is usually slightly lower than training accuracy. A small gap (1-3%) is normal. A large gap indicates overfitting.

- **Loss vs. Accuracy**: Loss measures confidence; accuracy measures correctness. A model can have high accuracy but high loss if it's uncertain about correct predictions, or low accuracy but low loss if it's confidently wrong.

Step 5: Complete Example
------------------------

Here is the complete runnable code for MNIST handwritten digit recognition:

.. code-block:: python

    import sys
    import os
    import time
    
    # Import adnn modules
    import adnn.nn as nn
    import adnn.optim as opt
    from adnn.vision.datasets import MNIST
    from adnn.vision import transforms
    from adnn.utils.data import DataLoader


    class Classifier(nn.Module):
        """MNIST Handwritten Digit Classifier"""
        
        def __init__(self):
            super().__init__()
            
            # Network architecture
            self.model = nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, 200),
                nn.ReLU(),
                nn.Linear(200, 10)
            )
            
            # Loss function and optimizer
            self.loss_func = nn.CrossEntropyLoss()
            self.optimizer = opt.Adam(
                self.parameters(),
                lr=0.001,
                betas=(0.9, 0.999),
                weight_decay=0.0001
            )
        
        def forward(self, inputs):
            return self.model(inputs)
        
        def train_step(self, inputs, targets):
            outputs = self.forward(inputs)
            loss = self.loss_func(outputs, targets)
            self.optimizer.zero_grad(True)
            loss.backward()
            self.optimizer.step()
            return loss
        
        def evaluate(self, dataloader):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in dataloader:
                img_tensors, target_tensors = batch
                outputs = self.forward(img_tensors)
                
                loss = self.loss_func(outputs, target_tensors)
                total_loss += loss.item()
                
                predicted = outputs.argmax(dim=1)
                total += target_tensors.size(0)
                correct += (predicted == target_tensors).sum().item()
            
            accuracy = correct / total
            avg_loss = total_loss / len(dataloader)
            return accuracy, avg_loss


    def main():
        print("MNIST Handwritten Digit Recognition")
        
        # Step 1: Data preparation
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        print("Loading datasets...")
        train_dataset = MNIST(root='./data', train=True, transform=transform)
        test_dataset = MNIST(root='./data', train=False, transform=transform)
        
        train_loader = DataLoader(dataset=train_dataset, batch_size=100, shuffle=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)
        
        print(f"Training set size: {len(train_dataset)}")
        print(f"Test set size: {len(test_dataset)}")
        
        # Step 2: Create model
        print("\nInitializing model...")
        model = Classifier()
        
        # Step 3: Training
        print("\nStarting training...")
        epochs = 3
        train_start_time = time.time()
        
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            num_batches = len(train_loader)
            
            for batch_idx, batch in enumerate(train_loader):
                img_tensors, target_tensors = batch
                loss = model.train_step(img_tensors, target_tensors)
                epoch_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f'Epoch {epoch+1}/{epochs}, '
                          f'Batch {batch_idx}/{num_batches}, '
                          f'Loss: {loss.item():.4f}')
            
            avg_loss = epoch_loss / num_batches
            print(f'Epoch {epoch+1}/{epochs} completed, '
                  f'Average Loss: {avg_loss:.4f}')
            
            # Step 4: Evaluation
            model.eval()
            test_accuracy, test_loss = model.evaluate(test_loader)
            print(f'Test Accuracy: {test_accuracy:.4f}, '
                  f'Test Loss: {test_loss:.4f}')
            print('-' * 50)
        
        train_end_time = time.time()
        print(f"Total training time: {train_end_time - train_start_time:.2f} seconds")


    if __name__ == "__main__":
        main()

Expected Output
~~~~~~~~~~~~~~~

When you run the complete example, you should see output similar to:

.. code-block:: text

    MNIST Handwritten Digit Recognition
    Loading datasets...
    Training set size: 60000
    Test set size: 10000
    
    Initializing model...
    
    Starting training...
    Epoch 1/3, Batch 0/600, Loss: 2.3124
    Epoch 1/3, Batch 100/600, Loss: 0.5231
    Epoch 1/3, Batch 200/600, Loss: 0.3412
    Epoch 1/3, Batch 300/600, Loss: 0.2894
    Epoch 1/3, Batch 400/600, Loss: 0.2543
    Epoch 1/3, Batch 500/600, Loss: 0.1987
    Epoch 1/3 completed, Average Loss: 0.3124
    Test Accuracy: 0.9123, Test Loss: 0.2987
    --------------------------------------------------
    Epoch 2/3, Batch 0/600, Loss: 0.1876
    Epoch 2/3, Batch 100/600, Loss: 0.1654
    ...
    Test Accuracy: 0.9456, Test Loss: 0.1876
    --------------------------------------------------
    Epoch 3/3 completed
    Test Accuracy: 0.9567, Test Loss: 0.1456
    --------------------------------------------------
    Total training time: 45.23 seconds

**Interpreting the Results:**

- **Epoch 1**: Loss decreases from ~2.3 to ~0.3, accuracy ~91%. The model is learning basic patterns.
- **Epoch 2**: Loss ~0.18, accuracy ~94%. The model is refining its understanding.
- **Epoch 3**: Loss ~0.14, accuracy ~95%. The model has converged to a good solution.

A final accuracy of 95-97% is excellent for this simple network. More complex architectures (CNNs) can achieve 99%+.

Key Concepts Summary
--------------------

Dataset and DataLoader
~~~~~~~~~~~~~~~~~~~~~~

- **Dataset**: Abstract base class for data representation, requires ``__len__`` and ``__getitem__``. Use built-in datasets for common tasks or create custom datasets for your own data.
- **DataLoader**: Handles batching, shuffling, and loading data efficiently. Batch training improves computational efficiency and gradient stability.
- **Transforms**: Preprocessing pipeline for data augmentation and normalization. Essential for preparing data for neural network training.

Neural Network Components
~~~~~~~~~~~~~~~~~~~~~~~~~~

- **nn.Module**: Base class for all neural network modules. Manages parameters and provides training infrastructure.
- **nn.Sequential**: Container for stacking layers sequentially. Simplifies forward pass definition.
- **nn.Flatten**: Reshapes multi-dimensional input (images) into 1D vectors for fully connected layers.
- **nn.Linear**: Fully connected layer that learns linear transformations. Core building block of neural networks.
- **nn.ReLU**: Activation function introducing non-linearity. Enables learning of complex patterns.
- **nn.CrossEntropyLoss**: Loss function for multi-class classification. Measures prediction error.
- **Optimizer (Adam)**: Algorithm for updating parameters based on gradients. Adam adapts learning rates per parameter.

Training Process
~~~~~~~~~~~~~~~~

- **Forward Pass**: Compute model predictions by propagating input through the network.
- **Loss Calculation**: Measure difference between predictions and targets using loss function.
- **Backward Pass**: Compute gradients via backpropagation to determine how to adjust parameters.
- **Parameter Update**: Optimizer adjusts parameters using gradients and learning rate.
- **Epoch**: One complete pass through the training dataset. Multiple epochs are needed for convergence.

Evaluation
~~~~~~~~~~

- **model.eval()**: Set model to evaluation mode (disables dropout, etc.).
- **argmax**: Get predicted class from output logits by selecting the highest score.
- **Accuracy**: Percentage of correct predictions. Test accuracy measures generalization to unseen data.
- **Overfitting**: When training accuracy is much higher than test accuracy. Use regularization to prevent it.

Module Class and Containers
===========================

All neural network modules in adnn inherit from the ``nn.Module`` class, which is the foundation for building neural networks. This section details the core functionality, parameter management, and usage methods of various container classes.

Module Class Core Functionality
-------------------------------

The ``nn.Module`` class provides the following core functionalities:

- **Parameter Management**: Automatically tracks and manages learnable parameters
- **Submodule Management**: Supports nested submodules, forming hierarchical structures
- **Device Management**: Supports moving modules to different devices (CPU/GPU)
- **Forward Propagation**: Defines the data flow path through the network
- **State Management**: Supports training/evaluation mode switching
- **Hook Management**: Supports registering forward/backward hooks for debugging, feature extraction, and gradient modification

Module Class Main Methods
-------------------------

.. list-table:: Module Class Main Methods
   :widths: 20 30 50
   :header-rows: 1

   * - Method Name
     - Description
     - Usage Example
   * - ``__init__()``
     - Initialize the module, create core data structures
     - ``super(MyModule, self).__init__()``
   * - ``forward(*args, **kwargs)``
     - Define forward propagation logic, must be implemented by subclasses
     - ``def forward(self, x): return self.layer(x)``
   * - ``__call__(*args, **kwargs)``
     - Module call interface, internally calls forward method
     - ``output = model(input_data)``
   * - ``parameters(recurse=True)``
     - Return iterator over all parameters
     - ``for param in model.parameters(): print(param.shape)``
   * - ``named_parameters(prefix='', recurse=True)``
     - Return iterator over named parameters
     - ``for name, param in model.named_parameters(): print(name, param.shape)``
   * - ``buffers(recurse=True)``
     - Return iterator over all buffers
     - ``for buffer in model.buffers(): print(buffer.shape)``
   * - ``named_buffers(prefix='', recurse=True)``
     - Return iterator over named buffers
     - ``for name, buffer in model.named_buffers(): print(name, buffer.shape)``
   * - ``children()``
     - Return iterator over direct submodules
     - ``for child in model.children(): print(child)``
   * - ``modules()``
     - Return iterator over all submodules (including self)
     - ``for module in model.modules(): print(module)``
   * - ``named_modules(prefix='', recurse=True)``
     - Return iterator over named modules
     - ``for name, module in model.named_modules(): print(name, module)``
   * - ``train(mode=True)``
     - Set module to training mode
     - ``model.train()``
   * - ``eval()``
     - Set module to evaluation mode
     - ``model.eval()``
   * - ``to(device)``
     - Move module to specified device
     - ``model.to('cuda')``
   * - ``cuda()``
     - Move module to CUDA device
     - ``model.cuda()``
   * - ``cpu()``
     - Move module to CPU device
     - ``model.cpu()``
   * - ``zero_grad(set_to_none=False)``
     - Clear gradients of all parameters
     - ``model.zero_grad()``
   * - ``requires_grad_(requires_grad=True)``
     - Set whether parameters require gradients
     - ``model.requires_grad_(False)  # Freeze parameters``
   * - ``state_dict(destination=None, prefix='', keep_vars=False)``
     - Return module state dictionary
     - ``state = model.state_dict()``
   * - ``load_state_dict(state_dict, strict=True, assign=False)``
     - Load state dictionary into module
     - ``model.load_state_dict(state, assign=True)``
   * - ``get_extra_state()``
     - Return extra state to save in the state dictionary
     - ``return self.extra_state``
   * - ``set_extra_state(state)``
     - Restore extra state loaded from the state dictionary
     - ``self.extra_state = state``
   * - ``register_state_dict_pre_hook(hook)``
     - Run a hook before saving each module's state
     - ``handle = model.register_state_dict_pre_hook(hook)``
   * - ``register_state_dict_post_hook(hook)``
     - Modify a state dictionary in place after saving
     - ``handle = model.register_state_dict_post_hook(hook)``
   * - ``register_load_state_dict_pre_hook(hook)``
     - Run a hook before loading each module's state
     - ``handle = model.register_load_state_dict_pre_hook(hook)``
   * - ``register_load_state_dict_post_hook(hook)``
     - Inspect or modify incompatible keys after loading
     - ``handle = model.register_load_state_dict_post_hook(hook)``
   * - ``register_parameter(name, param)``
     - Register parameter to module
     - ``self.register_parameter('weight', nn.Parameter(adnn.randn(10, 5)))``
   * - ``register_buffer(name, tensor, persistent=True)``
     - Register a persistent or non-persistent buffer
     - ``self.register_buffer('temporary', adnn.zeros(10), persistent=False)``
   * - ``add_module(name, module)``
     - Explicitly add submodule
     - ``self.add_module('linear', nn.Linear(10, 5))``
   * - ``register_forward_pre_hook(hook, *, prepend=False, with_kwargs=False)``
     - Register forward pre-hook
     - ``handle = model.register_forward_pre_hook(my_hook)``
   * - ``register_forward_hook(hook, *, prepend=False, with_kwargs=False, always_call=False)``
     - Register forward post-hook
     - ``handle = model.register_forward_hook(my_hook)``
   * - ``register_full_backward_pre_hook(hook, prepend=False)``
     - Register backward pre-hook
     - ``handle = model.register_full_backward_pre_hook(my_hook)``
   * - ``register_full_backward_hook(hook, prepend=False)``
     - Register backward post-hook
     - ``handle = model.register_full_backward_hook(my_hook)``
   * - ``apply(fn)``
     - Recursively apply function to all submodules
     - ``model.apply(init_weights)``
   * - ``get_parameter(target)``
     - Get parameter by name
     - ``param = model.get_parameter('layer1.weight')``
   * - ``get_submodule(target)``
     - Get submodule by name
     - ``module = model.get_submodule('layer1.conv1')``
   * - ``get_buffer(target)``
     - Get buffer by name
     - ``buffer = model.get_buffer('bn1.running_mean')``
   * - ``has_parameter(target)``
     - Check if parameter exists
     - ``if model.has_parameter('weight'): ...``
   * - ``has_buffer(target)``
     - Check if buffer exists
     - ``if model.has_buffer('running_mean'): ...``
   * - ``set_parameter(name, param)``
     - Set parameter by name
     - ``model.set_parameter('weight', new_param)``
   * - ``set_buffer(name, tensor)``
     - Set buffer by name
     - ``model.set_buffer('running_mean', new_tensor)``
   * - ``delete_parameter(target)``
     - Delete parameter by name
     - ``model.delete_parameter('old_weight')``
   * - ``delete_buffer(target)``
     - Delete buffer by name
     - ``model.delete_buffer('old_buffer')``
   * - ``copy()``
     - Create shallow copy of module
     - ``new_model = model.copy()``
   * - ``deepcopy()``
     - Create deep copy of module
     - ``new_model = model.deepcopy()``

Creating Custom Modules
-----------------------

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    class MyNetwork(nn.Module):
        def __init__(self):
            super(MyNetwork, self).__init__()
            # Define submodules
            self.linear1 = nn.Linear(10, 50)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(50, 1)
        
        def forward(self, x):
            # Define forward propagation logic
            x = self.linear1(x)
            x = self.relu(x)
            x = self.linear2(x)
            return x
    
    # Create instance
    model = MyNetwork()
    print(model)

Container Classes
-----------------

adnn provides several container classes to organize and manage modules:

Sequential
~~~~~~~~~~

The ``Sequential`` container executes modules in sequence, suitable for simple linear network structures:

**Parameters**:

- Accepts module lists or keyword arguments

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Method 1: Using module list
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5)
    )
    
    # Method 2: Using keyword arguments
    model = nn.Sequential(
        linear1=nn.Linear(10, 20),
        relu=nn.ReLU(),
        linear2=nn.Linear(20, 5)
    )
    
    # Forward pass
    x = adnn.randn(32, 10)
    output = model(x)
    print(output.shape)  # [32, 5]

ModuleList
~~~~~~~~~~

The ``ModuleList`` container stores module lists, allowing access by index, suitable for scenarios requiring dynamic control of forward propagation:

**Parameters**:

- ``modules``: Module list (optional)

**Main Methods**:

- ``append(module)``: Add module
- ``extend(modules)``: Extend module list
- ``insert(index, module)``: Insert module

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create module list
    layers = nn.ModuleList([
        nn.Linear(10, 20),
        nn.ReLU()
    ])
    
    # Add more modules
    layers.append(nn.Linear(20, 10))
    layers.append(nn.ReLU())
    layers.append(nn.Linear(10, 5))
    
    # Forward pass
    x = adnn.randn(32, 10)
    for i, layer in enumerate(layers):
        x = layer(x)
        print(f"After layer {i}: {x.shape}")
    
    print(f"Final output shape: {x.shape}")  # [32, 5]

ModuleDict
~~~~~~~~~~

The ``ModuleDict`` container uses a dictionary to store modules, allowing access by key, suitable for scenarios requiring selection of different modules based on conditions:

**Parameters**:

- ``modules``: Module dictionary (optional)

**Main Methods**:

- ``update(modules)``: Update module dictionary
- ``pop(key)``: Remove and return module with specified key

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create module dictionary
    layers = nn.ModuleDict({
        'linear1': nn.Linear(10, 20),
        'relu': nn.ReLU(),
        'linear2': nn.Linear(20, 5)
    })
    
    # Add new module
    layers.update({'dropout': nn.Dropout(p=0.5)})
    
    # Forward pass
    x = adnn.randn(32, 10)
    x = layers['linear1'](x)
    x = layers['relu'](x)
    x = layers['dropout'](x)
    x = layers['linear2'](x)
    
    print(x.shape)  # [32, 5]

ParameterList
~~~~~~~~~~~~~

The ``ParameterList`` container is specifically designed for storing parameter lists:

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create parameter list
    params = nn.ParameterList([
        nn.Parameter(adnn.randn(10, 20)),
        nn.Parameter(adnn.randn(20))
    ])
    
    # Add more parameters
    params.append(nn.Parameter(adnn.randn(20, 5)))
    
    # Index access
    weight = params[0]
    bias = params[1]

ParameterDict
~~~~~~~~~~~~~

The ``ParameterDict`` container is specifically designed for storing parameter dictionaries:

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create parameter dictionary
    params = nn.ParameterDict({
        'w1': nn.Parameter(adnn.randn(10, 20)),
        'b1': nn.Parameter(adnn.randn(20)),
        'w2': nn.Parameter(adnn.randn(20, 5)),
        'b2': nn.Parameter(adnn.randn(5))
    })
    
    # Access by key
    weight1 = params['w1']
    bias1 = params['b1']

Activation Functions
====================

Activation functions are important components in neural networks, introducing non-linear characteristics that enable networks to learn complex function mappings.

Activation Function List
------------------------

.. list-table:: Activation Functions Supported by adnn
   :widths: 15 20 25 25 15
   :header-rows: 1

   * - Function Name
     - Description
     - Application Scenarios
     - Parameter Meanings
     - Notes
   * - ``ReLU``
     - Rectified Linear Unit, outputs max(0, x)
     - Default choice for most deep learning models
     - No parameters
     - May produce "dying neuron" problem
   * - ``LeakyReLU``
     - ReLU with leak, small slope in negative region
     - Solving ReLU's dying neuron problem
     - ``negative_slope``: Slope in negative region, default 0.01
     - Slightly higher computational cost than ReLU
   * - ``RReLU``
     - Randomized Leaky ReLU, random slope during training
     - Provides regularization effect
     - ``lower``: Lower bound of slope, default 1/8
       ``upper``: Upper bound of slope, default 1/3
     - Random during training, fixed during evaluation
   * - ``PReLU``
     - Parametric ReLU, learnable slope
     - Scenarios requiring adaptive negative slope
     - ``num_parameters``: Number of parameters
       ``init``: Initial value, default 0.25
     - Adds few parameters, stronger expressiveness
   * - ``Sigmoid``
     - S-shaped activation function, outputs (0, 1)
     - Output layer in binary classification tasks
     - No parameters
     - Suffers from gradient vanishing problem
   * - ``Tanh``
     - Hyperbolic tangent function, outputs (-1, 1)
     - RNN and other sequence models
     - No parameters
     - Zero-centered, converges faster than Sigmoid
   * - ``Softmax``
     - Normalized exponential function, outputs probability distribution
     - Output layer in multi-class classification tasks
     - ``dim``: Calculation dimension, default -1
     - Usually used with cross-entropy loss
   * - ``LogSoftmax``
     - Logarithm of Softmax
     - Multi-class tasks, used with NLLLoss
     - ``dim``: Calculation dimension, default -1
     - Better numerical stability
   * - ``GELU``
     - Gaussian Error Linear Unit
     - Common choice in Transformer models
     - ``approximate``: exact ``'none'`` or ``'tanh'`` approximation, default ``'none'``
     - Exact mode rejects complex inputs; tanh mode supports the complex analytic extension
   * - ``ELU``
     - Exponential Linear Unit
     - Scenarios requiring zero-centered output
     - ``alpha``: Negative saturation parameter, default 1.0
     - Output mean close to zero
   * - ``CELU``
     - Continuously Differentiable Exponential Linear Unit
     - Scenarios requiring smooth gradients
     - ``alpha``: Formula parameter, default 1.0
     - Continuously differentiable at x=0
   * - ``SELU``
     - Scaled Exponential Linear Unit
     - Deep networks, self-normalizing scenarios
     - No parameters
     - Self-normalization with proper initialization
   * - ``SiLU``
     - Sigmoid Linear Unit (Swish)
     - Modern deep networks
     - No parameters
     - Smooth non-monotonic, excellent performance
   * - ``Softplus``
     - Softplus function, smooth approximation of ReLU
     - Scenarios requiring smooth activation
     - ``beta``: Smoothness parameter, default 1.0
       ``threshold``: Threshold, default 20
     - Differentiable everywhere, no hard threshold
   * - ``SwiGLU``
     - Swish-Gated Linear Unit, fused Linear + SiLU gate
     - LLaMA / Mistral / Gemma style transformer FFN blocks
     - ``in_features``: Input feature size
       ``hidden_features``: Output size, default equals ``in_features``
       ``bias``: Whether the linear layer uses bias, default True
     - Single fused linear splits into ``silu(gate) * up``, both paths from one weight matrix

Loss Functions
==============

Loss functions are used to measure the difference between model predictions and true target values, and are core components of model training.

Loss Function List
------------------

.. list-table:: Loss Functions Supported by adnn
   :widths: 15 20 25 25 15
   :header-rows: 1

   * - Function Name
     - Description
     - Application Scenarios
     - Parameter Meanings
     - Notes
   * - ``MSELoss``
     - Mean Squared Error loss
     - Regression tasks
     - ``reduction``: Aggregation method, default 'mean'
     - Sensitive to outliers
   * - ``L1Loss``
     - L1 loss (absolute error)
     - Regression tasks insensitive to outliers
     - ``reduction``: Aggregation method, default 'mean'
     - Gradient discontinuous at origin
   * - ``SmoothL1Loss``
     - Smooth L1 loss (Huber loss)
     - Regression tasks robust to outliers
     - ``beta``: Threshold, default 1.0
       ``reduction``: Aggregation method, default 'mean'
     - Combines advantages of L1 and L2
   * - ``CrossEntropyLoss``
     - Cross entropy loss, combining log_softmax and nll_loss
     - Multi-class classification tasks
     - ``weight``: Class weights
       ``ignore_index``: Ignored target value
       ``reduction``: Aggregation method, default 'mean'
     - Input is raw logits, no need for softmax
   * - ``NLLLoss``
     - Negative Log Likelihood loss
     - Multi-class tasks, used with LogSoftmax
     - ``weight``: Class weights
       ``ignore_index``: Ignored target value
       ``reduction``: Aggregation method, default 'mean'
     - Input should be log probabilities
   * - ``BCELoss``
     - Binary cross entropy loss on probability inputs
     - Binary classification tasks
     - ``weight``: Sample weights
       ``reduction``: Aggregation method, default 'mean'
     - Input must be probabilities; log is clamped to -100
   * - ``BCEWithLogitsLoss``
     - Binary cross entropy loss with logits
     - Binary classification tasks
     - ``weight``: Sample weights
       ``pos_weight``: Positive class weight
       ``reduction``: Aggregation method, default 'mean'
     - Input is raw logits, no need for sigmoid
   * - ``KLDivLoss``
     - Kullback-Leibler divergence in point-wise form
     - Distribution alignment, knowledge distillation
     - ``reduction``: 'none' | 'mean' | 'sum' | 'batchmean', default 'mean'
       ``log_target``: Whether target is in log space, default False
     - Use 'batchmean' for the mathematical KL divergence
   * - ``HuberLoss``
     - Huber loss, robust to outliers
     - Regression tasks sensitive to outliers
     - ``delta``: Threshold, default 1.0
     - Moderate computational cost
   * - ``PoissonNLLLoss``
     - Poisson negative log likelihood loss
     - Count regression tasks
     - ``log_input``: Input in log space, default True
       ``full``: Include the Stirling term, default False
       ``eps``: Numerical guard for ``log_input=False``, default 1e-8
     - Target must be non-negative counts
   * - ``GaussianNLLLoss``
     - Gaussian negative log likelihood loss
     - Uncertainty-aware regression (predicting mean and variance)
     - ``full``: Include 0.5 * log(2 * pi), default False
       ``eps``: Lower bound of variance, default 1e-6
     - Negative variance raises ValueError

Initialization Module
=====================

adnn's initialization module (``adnn.nn.init``) provides a series of utility functions for initializing neural network parameters, maintaining interface consistency with PyTorch's ``nn.init`` module. Proper parameter initialization is crucial for neural network training, helping models converge faster and achieve better performance.

**Main Features**:

- **Basic Initialization**: Uniform distribution, normal distribution, constant, zeros, identity matrix, etc.
- **Advanced Initialization**: Xavier (Glorot) initialization, Kaiming (He) initialization, orthogonal initialization, etc.
- **Gain Calculation**: Calculate recommended gain values based on activation functions

**Usage**:

.. code-block:: python

    import adnn
    from adnn import nn
    
    # Create a tensor
    w = adnn.empty(3, 5)
    
    # Use Xavier uniform initialization
    nn.init.xavier_uniform_(w)
    
    # Use Kaiming normal initialization (for ReLU)
    nn.init.kaiming_normal_(w, mode='fan_in', nonlinearity='relu')

Initialization Functions List
-----------------------------

.. list-table:: Initialization Functions Supported by adnn
   :widths: 18 25 30 27
   :header-rows: 1

   * - Function Name
     - Description
     - Usage Scenarios
     - Parameters
   * - ``uniform_``
     - Uniform distribution initialization
     - General weight initialization
     - ``a``: Lower bound, default 0.0
       ``b``: Upper bound, default 1.0
   * - ``normal_``
     - Normal distribution initialization
     - General weight initialization
     - ``mean``: Mean, default 0.0
       ``std``: Standard deviation, default 1.0
   * - ``trunc_normal_``
     - Truncated normal distribution initialization
     - Initialization with value range constraints
     - ``mean``: Mean, default 0.0
       ``std``: Standard deviation, default 1.0
       ``a``: Lower bound, default -2.0
       ``b``: Upper bound, default 2.0
   * - ``constant_``
     - Constant initialization
     - Bias initialization
     - ``val``: Fill value
   * - ``ones_``
     - All-ones initialization
     - Specific layer initialization
     - No parameters
   * - ``zeros_``
     - All-zeros initialization
     - Initialize bias to zero
     - No parameters
   * - ``eye_``
     - Identity matrix initialization
     - Preserve input features in linear layers
     - No parameters (2D tensors only)
   * - ``dirac_``
     - Dirac delta initialization
     - Preserve input channels in convolutional layers
     - ``groups``: Number of groups, default 1
   * - ``xavier_uniform_``
     - Xavier uniform initialization
     - Symmetric activation functions (Sigmoid/Tanh)
     - ``gain``: Gain factor, default 1.0
   * - ``xavier_normal_``
     - Xavier normal initialization
     - Symmetric activation functions
     - ``gain``: Gain factor, default 1.0
   * - ``kaiming_uniform_``
     - Kaiming uniform initialization
     - ReLU and its variants
     - ``a``: Negative slope, default 0
       ``mode``: 'fan_in' or 'fan_out'
       ``nonlinearity``: Activation function name
   * - ``kaiming_normal_``
     - Kaiming normal initialization
     - ReLU and its variants
     - Same as ``kaiming_uniform_``
   * - ``orthogonal_``
     - Orthogonal initialization
     - RNN and sequence models
     - ``gain``: Gain factor, default 1.0
   * - ``sparse_``
     - Sparse initialization
     - Scenarios requiring sparse weights
     - ``sparsity``: Sparsity ratio
       ``std``: Standard deviation, default 0.01
   * - ``calculate_gain``
     - Calculate gain value
     - Compute scaling factor for custom initialization
     - ``nonlinearity``: Activation function name
       ``param``: Optional parameter

Gain Value Reference Table
--------------------------

The ``calculate_gain`` function returns recommended gain values based on activation functions:

.. list-table:: Gain Values for Different Activation Functions
   :widths: 30 30 40
   :header-rows: 1

   * - Activation Function
     - Gain Value
     - Description
   * - Linear / Identity
     - 1
     - Linear transformation
   * - Conv{1,2,3}D
     - 1
     - Convolutional layers
   * - Sigmoid
     - 1
     - S-shaped activation
   * - Tanh
     - 5/3
     - Hyperbolic tangent
   * - ReLU
     - sqrt(2)
     - Rectified Linear Unit
   * - Leaky ReLU
     - sqrt(2/(1+negative_slope^2))
     - Leaky ReLU
   * - SELU
     - 3/4
     - Self-Normalizing ELU

Usage Examples
--------------

**Example 1: Xavier Initialization for Linear Layer**

.. code-block:: python

    import adnn
    from adnn import nn
    
    # Create linear layer
    linear = nn.Linear(784, 256)
    
    # Xavier uniform initialization (for Tanh/Sigmoid)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)

**Example 2: Kaiming Initialization for Convolutional Layer**

.. code-block:: python

    import adnn
    from adnn import nn
    
    # Create convolutional layer
    conv = nn.Conv2d(3, 64, kernel_size=3)
    
    # Kaiming normal initialization (for ReLU)
    nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
    nn.init.zeros_(conv.bias)

**Example 3: Custom Initialization**

.. code-block:: python

    import adnn
    from adnn import nn
    import math
    
    # Create tensor
    w = adnn.empty(256, 128)
    
    # Calculate gain value
    gain = nn.init.calculate_gain('leaky_relu', 0.2)
    
    # Use calculated gain for Xavier initialization
    nn.init.xavier_uniform_(w, gain=gain)

Basic Network Layers
====================

Linear Layer (Linear)
---------------------

Linear layer (also known as fully connected layer) performs affine transformation on input data. It is one of the most fundamental layers in neural networks.

**Purpose**:

- Implements linear transformation: ``output = input @ weight.T + bias``
- Commonly used for feature transformation, final classification layer, and dimension conversion in networks
- Basic building block for constructing Multi-Layer Perceptrons (MLP)

**Parameters**:

- ``in_features``: Input feature dimension
- ``out_features``: Output feature dimension
- ``bias``: Whether to use bias, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create linear layer
    linear = nn.Linear(in_features=20, out_features=10)
    
    # Forward pass
    x = adnn.randn(32, 20)
    output = linear(x)
    print(output.shape)  # [32, 10]

Dropout Layer
-------------

Dropout layer prevents overfitting by randomly deactivating neurons. It is a commonly used regularization technique.

**Purpose**:

- Prevents neural network overfitting and improves model generalization
- Randomly sets some neuron outputs to zero during training, forcing the network to learn more robust feature representations
- Commonly used after fully connected layers, especially in deep networks

**Parameters**:

- ``p``: Dropout probability in [0, 1], default 0.5; p=1 produces zero outputs and zero input gradients

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create dropout layer
    dropout = nn.Dropout(p=0.5)
    
    # Forward pass (training mode)
    x = adnn.randn(4, 16)
    dropout.train()
    output_train = dropout(x)
    
    # Forward pass (evaluation mode)
    dropout.eval()
    output_eval = dropout(x)

Dropout2d Layer
---------------

Dropout2d layer randomly drops entire feature maps at the channel level, suitable for convolutional neural networks.

**Purpose**:

- Specifically designed for regularization of 2D convolutional feature maps (shape ``(N, C, H, W)``)
- Drops entire channels randomly rather than individual pixels, preserving spatial correlation of feature maps
- Commonly used after convolutional layers to prevent overfitting in CNNs

**Parameters**:

- ``p``: Dropout probability, default 0.5

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create Dropout2d layer
    dropout2d = nn.Dropout2d(p=0.5)
    
    # Forward pass (input shape [N, C, H, W])
    x = adnn.randn(4, 16, 32, 32)
    dropout2d.train()
    output = dropout2d(x)
    print(output.shape)  # [4, 16, 32, 32]

Dropout3d Layer
---------------

Dropout3d layer randomly drops entire 3D feature maps at the channel level, suitable for 3D convolutional neural networks.

**Purpose**:

- Specifically designed for regularization of 3D convolutional feature maps (shape ``(N, C, D, H, W)``)
- Drops entire 3D feature volumes at the channel level
- Commonly used in 3D convolutional networks for video processing, 3D medical imaging, etc.

**Parameters**:

- ``p``: Dropout probability, default 0.5

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create Dropout3d layer
    dropout3d = nn.Dropout3d(p=0.5)
    
    # Forward pass (input shape [N, C, D, H, W])
    x = adnn.randn(4, 16, 8, 32, 32)
    dropout3d.train()
    output = dropout3d(x)
    print(output.shape)  # [4, 16, 8, 32, 32]

Flatten Layer
-------------

Flatten layer flattens the input tensor within a specified dimension range.

**Purpose**:

- Flattens multi-dimensional tensors into 1D or lower-dimensional tensors, commonly used to connect convolutional and fully connected layers
- Preserves batch dimension while merging spatial and channel dimensions into feature vectors
- Bridge between convolutional and fully connected parts in CNN architectures

**Parameters**:

- ``start_dim``: Starting dimension for flattening, default 1
- ``end_dim``: Ending dimension for flattening, default -1

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    flatten = nn.Flatten()
    
    # Flatten (batch, 1, 28, 28) to (batch, 784)
    x = adnn.randn(32, 1, 28, 28)
    output = flatten(x)
    print(output.shape)  # [32, 784]

BatchNorm1d Layer
-----------------

1D batch normalization layer, normalizes the channel dimension for 2D or 3D inputs.

**Purpose**:

- Accelerates neural network training convergence and allows larger learning rates
- Reduces sensitivity to initialization and improves training stability
- Provides some regularization effect, reducing dependence on Dropout
- Commonly used after fully connected layers or 1D convolutional layers

**Parameters**:

- ``num_features``: Number of features (channel count C)
- ``eps``: Small constant for numerical stability, default 1e-5
- ``momentum``: Momentum for running statistics, default 0.1
- ``affine``: Whether to use learnable affine parameters, default True
- ``track_running_stats``: Whether to track running mean and variance, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create BatchNorm1d layer
    bn = nn.BatchNorm1d(num_features=100)
    
    # 2D input (N, C)
    x = adnn.randn(20, 100)
    output = bn(x)
    print(output.shape)  # [20, 100]
    
    # 3D input (N, C, L)
    x = adnn.randn(20, 100, 35)
    output = bn(x)
    print(output.shape)  # [20, 100, 35]

BatchNorm2d Layer
-----------------

2D batch normalization layer, normalizes the channel dimension for 4D inputs ``(N, C, H, W)``.

**Purpose**:

- Specifically designed for 2D convolutional neural networks, normalizes each channel's feature map
- Accelerates CNN training and improves model generalization
- Key component for building modern CNNs (e.g., ResNet, DenseNet)
- Usually placed after convolutional layers and before activation functions

**Parameters**:

- ``num_features``: Number of features (channel count C)
- ``eps``: Small constant for numerical stability, default 1e-5
- ``momentum``: Momentum for running statistics, default 0.1
- ``affine``: Whether to use learnable affine parameters, default True
- ``track_running_stats``: Whether to track running mean and variance, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create BatchNorm2d layer
    bn = nn.BatchNorm2d(num_features=64)
    
    # 4D input (N, C, H, W)
    x = adnn.randn(16, 64, 32, 32)
    output = bn(x)
    print(output.shape)  # [16, 64, 32, 32]

BatchNorm3d Layer
-----------------

3D batch normalization layer, normalizes the channel dimension for 5D inputs ``(N, C, D, H, W)``.

**Purpose**:

- Specifically designed for 3D convolutional neural networks, such as video processing and 3D medical image analysis
- Normalizes 3D feature volumes for each channel
- Important component of 3D CNN architectures (e.g., C3D, I3D)

**Parameters**:

- ``num_features``: Number of features (channel count C)
- ``eps``: Small constant for numerical stability, default 1e-5
- ``momentum``: Momentum for running statistics, default 0.1
- ``affine``: Whether to use learnable affine parameters, default True
- ``track_running_stats``: Whether to track running mean and variance, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create BatchNorm3d layer
    bn = nn.BatchNorm3d(num_features=32)
    
    # 5D input (N, C, D, H, W)
    x = adnn.randn(8, 32, 4, 16, 16)
    output = bn(x)
    print(output.shape)  # [8, 32, 4, 16, 16]

LayerNorm Layer
---------------

Layer normalization layer, normalizes all features of a single sample.

**Purpose**:

- Normalizes features of individual samples without relying on batch statistics
- Suitable for scenarios with batch size of 1 or dynamically changing batch sizes
- Core component of Transformer models, used as an alternative to BatchNorm
- Widely used in natural language processing tasks

**Parameters**:

- ``normalized_shape``: Dimensions to normalize, can be an integer or tuple
- ``eps``: Small constant for numerical stability, default 1e-5
- ``affine``: Whether to use a learnable affine weight, default True
- ``bias``: Whether to use a learnable bias when affine=True, default True; False registers bias as None

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create LayerNorm layer
    ln = nn.LayerNorm(normalized_shape=128)
    
    # Input can be any shape, last dimension must match normalized_shape
    x = adnn.randn(20, 128)
    output = ln(x)
    print(output.shape)  # [20, 128]
    
    # Multi-dimensional input
    x = adnn.randn(20, 10, 128)
    output = ln(x)
    print(output.shape)  # [20, 10, 128]

RMSNorm Layer
-------------

Root Mean Square Layer Normalization layer. Normalizes by the
root mean square of the input over specified trailing dimensions,
without subtracting the mean. Simpler than LayerNorm and often used
in LLaMA-family models.

**Purpose**:

- Normalizes the input by ``sqrt(mean(x^2) + eps)`` (no mean subtraction)
- Used as the pre-norm in LLaMA, Mistral and Gemma style transformers
- Computationally cheaper than LayerNorm while maintaining comparable quality
- Compatible with ``torch.nn.RMSNorm``

**Parameters**:

- ``normalized_shape``: Dimensions to normalize, can be an integer or tuple
- ``eps``: Value added to the mean square, default None, which uses the machine epsilon of the input's real dtype
- ``elementwise_affine``: Whether to use a learnable per-dimension
  affine weight, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create RMSNorm layer
    rms = nn.RMSNorm(normalized_shape=128)
    
    # Normalizes over the last dimension (128)
    x = adnn.randn(20, 128)
    output = rms(x)
    print(output.shape)  # [20, 128]
    
    # Normalizes over the last two dimensions together
    rms2 = nn.RMSNorm(normalized_shape=(10, 128))
    x = adnn.randn(20, 10, 128)
    output = rms2(x)
    print(output.shape)  # [20, 10, 128]

Embedding Layer
---------------

Embedding layer, converts int32 or int64 indices to fixed-size dense vector representations. Out-of-range indices raise IndexError.

**Purpose**:

- Maps discrete integer indices (such as word indices) to continuous vector representations
- Basic component for processing categorical features and sequential data (such as text, user IDs)
- Used as word embedding layer in NLP tasks
- Supports padding index (padding_idx) not participating in gradient computation

**Parameters**:

- ``num_embeddings``: Number of embedding vectors (vocabulary size)
- ``embedding_dim``: Dimension of each embedding vector
- ``padding_idx``: Padding index, embedding vectors at this index do not participate in gradient computation, default None
- ``max_norm``: Each forward pass in-place renormalizes only referenced embedding rows whose norms exceed this value, default None
- ``norm_type``: p-value for norm calculation, default 2 (L2 norm)
- ``scale_grad_by_freq``: Whether to scale gradients by frequency, default False
- ``sparse``: Sparse gradients are not supported; True raises NotImplementedError

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    
    # Create Embedding layer, vocabulary size 10000, embedding dimension 128
    embedding = nn.Embedding(num_embeddings=10000, embedding_dim=128)
    
    # Input is integer indices
    input_indices = adnn.tensor([1, 5, 10, 100])
    output = embedding(input_indices)
    print(output.shape)  # [4, 128]
    
    # Using padding_idx
    embedding_with_pad = nn.Embedding(10000, 128, padding_idx=0)
    input_with_pad = adnn.tensor([0, 1, 2, 0])  # 0 is the padding index
    output = embedding_with_pad(input_with_pad)

Module State Dictionaries
=========================

Purpose and Contents
--------------------

A module state dictionary is a checkpoint-friendly mapping from names to saved values. Use it to
save checkpoints during training, restore a model before resuming training or running inference,
and transfer learned weights into another compatible module. For a complete training checkpoint,
the model state can be stored alongside values such as the current epoch and optimizer state. For
inference, only the model state and a separately constructed module architecture are needed.

A state dictionary contains **state only**. It does not contain the module's Python class or its
``forward`` implementation, so loading a checkpoint does not recreate the architecture. Construct
the module first, then load the state into it.

.. list-table:: State Dictionary Contents
   :widths: 20 25 55
   :header-rows: 1

   * - State Kind
     - Example Keys
     - Save and Load Rule
   * - Parameters
     - ``weight``, ``0.weight``, ``0.bias``
     - Every registered ``Parameter`` whose value is not ``None`` is saved recursively. The same
       keys are used to restore the parameters.
   * - Persistent buffers
     - ``running_mean``, ``bn.running_var``
     - Buffers registered with ``persistent=True`` are saved when their value is not ``None`` and
       are required when their module is loaded.
   * - Non-persistent buffers
     - No state-dictionary key
     - Buffers registered with ``persistent=False`` remain available on the module but are omitted
       from the state dictionary and are not required during loading.
   * - Extra state
     - ``_extra_state``, ``encoder._extra_state``
     - A subclass that overrides ``get_extra_state()`` saves its return value under
       ``<prefix>_extra_state``, even when that value is ``None``. An overridden
       ``set_extra_state(state)`` restores the value.

The following example saves and restores a small ``Sequential`` model. The numeric indices in the
keys identify the positions of the two ``Linear`` layers in the container.

.. code-block:: python

    import adnn
    import adnn.nn as nn

    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )

    state = model.state_dict()
    print(list(state.keys()))
    # ['0.weight', '0.bias', '2.weight', '2.bias']
    adnn.save(state, 'sequential_state.pt')

    # Later, or in another process, construct the same architecture first.
    restored_model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )
    loaded_state = adnn.load('sequential_state.pt')
    result = restored_model.load_state_dict(loaded_state)
    print(result)
    # <All keys matched successfully>

For transfer learning, load a filtered state dictionary with ``strict=False`` so that intentionally
uninitialized or incompatible architectural entries can be handled explicitly; shape errors are
still reported as described below.

state_dict: Saving Module State
-------------------------------

Use ``state_dict`` to collect the parameters, persistent buffers, extra state, and corresponding
state of every descendant module. The resulting mapping can be passed directly to ``adnn.save`` or
inspected and filtered before saving.

.. code-block:: python

    Module.state_dict(destination=None, prefix='', keep_vars=False)

**Parameters**:

- ``destination``: An optional dictionary to populate. When omitted, a new ``OrderedDict`` is
  created. Supplying a destination is useful when combining state from several modules.
- ``prefix``: A string prepended to every key saved by this module and its descendants. The default
  is ``''``. For example, ``prefix='encoder.'`` produces keys such as ``'encoder.weight'``.
- ``keep_vars``: Controls the tensor objects placed in the result. With the default ``False``, each
  parameter or persistent buffer is represented by a detached TN that does not track gradients but
  still shares its underlying NumPy/CuPy storage with the module. With ``True``, the original
  Parameter/TN objects are returned.

**Returns**:

- The newly created ``OrderedDict`` when ``destination`` is omitted, or the exact ``destination``
  object supplied by the caller.

Keys are recursive and dot-separated. A local parameter named ``weight`` has the key ``weight``;
the same parameter inside a child named ``encoder`` has the key ``encoder.weight``. Parameters and
buffers registered as ``None`` are omitted. Consequently, a module such as ``Linear(bias=False)``
can save and load its own state without requiring a ``bias`` entry.

.. code-block:: python

    from collections import OrderedDict

    destination = OrderedDict()
    returned = model.state_dict(destination=destination, prefix='student.')

    assert returned is destination
    assert 'student.0.weight' in destination

.. note::

   The default result is not an independent copy of tensor storage. Its detached TN values share
   storage with the module, so later in-place changes to the module can also change values already
   present in the state dictionary. Serialize the state before such changes, or make an independent
   copy when a stable in-memory snapshot is required.

load_state_dict: Restoring Module State
---------------------------------------

Use ``load_state_dict`` to restore a saved mapping into an existing module and all of its
descendants. This is the inverse of ``state_dict``: construct the architecture, load the serialized
mapping with ``adnn.load`` if necessary, and then call this method.

.. code-block:: python

    Module.load_state_dict(state_dict, strict=True, assign=False)

**Parameters**:

- ``state_dict``: A mapping from state-dictionary keys to values. Parameter and buffer values may be
  TN objects, NumPy arrays, or CuPy arrays. An ``_extra_state`` value may contain the custom object
  expected by the module's ``set_extra_state`` implementation.
- ``strict``: If ``True`` (the default), missing keys and unexpected keys cause a ``RuntimeError``.
  If ``False``, those two categories are returned for inspection instead of causing an exception.
  This option does not relax value validation.
- ``assign``: If ``False`` (the default), copy values into the module's existing parameter and buffer
  objects. If ``True``, replace those registered objects with objects based on the input values.
  The two modes are compared below.

**Returns**:

- An ``_IncompatibleKeys`` NamedTuple with two list fields:

  - ``missing_keys``: Keys required by the module but absent from ``state_dict``.
  - ``unexpected_keys``: Keys present in ``state_dict`` that do not match module state.

  Keys are reported in registration order without duplicates. When both lists are empty, the
  result displays ``<All keys matched successfully>``.

**Exceptions**:

- ``TypeError``: ``state_dict`` is not a mapping.
- ``RuntimeError``: ``strict=True`` and missing or unexpected keys remain after hooks run. A
  ``RuntimeError`` is also raised for invalid parameter/buffer value types, shape mismatches, copy
  failures, and exceptions from an extra-state setter. These errors are not suppressed by
  ``strict=False``.

Parameter and buffer shapes must match exactly; broadcasting is never used to resolve a mismatch.
For compatibility with legacy checkpoints, a one-dimensional value loaded into a scalar parameter
or buffer is reduced to its first element. Lists, Python scalars, and other arbitrary objects are not valid
parameter or buffer values, and a failed conversion never silently fills a parameter with zeros.

**Loading a subset for transfer learning**:

Remove entries that should retain the target model's initialization, then use ``strict=False`` and
inspect the returned lists. In this example, the output layer of ``fine_tuned`` keeps its existing
initialization.

.. code-block:: python

    pretrained = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )
    fine_tuned = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )

    transferred_state = pretrained.state_dict()
    del transferred_state['2.weight']
    del transferred_state['2.bias']

    result = fine_tuned.load_state_dict(transferred_state, strict=False)
    assert result.missing_keys == ['2.weight', '2.bias']
    assert result.unexpected_keys == []

**Choosing between copying and assignment**:

.. list-table:: Effects of ``assign``
   :widths: 22 39 39
   :header-rows: 1

   * - Aspect
     - ``assign=False``
     - ``assign=True``
   * - Object identity
     - Existing Parameter/TN objects are retained and updated in place.
     - Registered parameter and buffer objects are replaced. An input Parameter is reused; other
       TN inputs are wrapped as Parameter where necessary. NumPy/CuPy inputs are converted to TN
       or Parameter rather than registered as bare arrays.
   * - Dtype and device
     - The target object's dtype and device are preserved while values are copied.
     - The replacement adopts the input value's dtype and device.
   * - ``requires_grad``
     - Each target Parameter retains its existing setting.
     - Each replacement Parameter retains the target module parameter's previous setting, even
       when an input Parameter object is reused.

.. code-block:: python

    source = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    target.weight.requires_grad = False
    previous_weight = target.weight

    target.load_state_dict(source.state_dict(), assign=True)

    assert target.weight is not previous_weight
    assert target.weight.requires_grad is False

Create optimizers **after** an ``assign=True`` load. An optimizer created earlier can hold references
to parameter objects that the assignment load has replaced.

Non-Persistent Buffers
----------------------

Register a non-persistent buffer when a module needs tensor state for computation but that state
should not become part of a checkpoint, such as a temporary workspace or a recreatable cache.
Unlike a parameter, a buffer is not a learned model parameter; unlike a persistent buffer, a
non-persistent buffer is not serialized by ``state_dict``.

.. code-block:: python

    Module.register_buffer(name, a_tensor, persistent=True)

**Parameters**:

- ``name``: The buffer name. It is used for attribute access, buffer iteration, and, for persistent
  buffers, the local state-dictionary key.
- ``a_tensor``: The TN to register, or ``None`` for an empty registered placeholder.
- ``persistent``: If ``True`` (the default), include a non-``None`` buffer in ``state_dict`` and
  require it during loading. If ``False``, omit it from the state dictionary and do not require it
  during loading.

**Returns**:

- ``None``. Access the registered value through the module attribute or buffer iterators.

.. code-block:: python

    import adnn
    import adnn.nn as nn

    module = nn.Linear(3, 2)
    module.register_buffer('temporary', adnn.zeros(2), persistent=False)

    # The buffer remains accessible and is still a registered buffer.
    print(module.temporary)
    assert 'temporary' in dict(module.named_buffers())

    # It is neither saved nor required when loading.
    state = module.state_dict()
    assert 'temporary' not in state
    module.load_state_dict(state)

    # Explicitly supplying an omitted key makes it unexpected.
    state_with_temporary = dict(state)
    state_with_temporary['temporary'] = adnn.ones(2)
    result = module.load_state_dict(state_with_temporary, strict=False)
    assert result.unexpected_keys == ['temporary']

Non-persistent buffers are available through attribute access, ``buffers()``, and
``named_buffers()``. Assigning a new TN to an existing buffer attribute preserves its persistence
setting. Calling ``register_buffer`` again updates that setting according to the new ``persistent``
argument; in particular, re-registering with ``persistent=True`` makes the buffer persistent.
Deleting the attribute with ``del module.temporary`` removes both the buffer and its non-persistent
marker, so a later registration uses the newly supplied ``persistent`` argument.

extra-state: Saving Custom State
--------------------------------

Use extra state for custom serializable information that is neither a parameter nor a buffer, such
as module-specific options or bookkeeping needed to reproduce behavior. Each module stores this
information under its own ``<prefix>_extra_state`` key, so nested modules have independent entries.

**Module.get_extra_state()**

.. code-block:: python

    Module.get_extra_state()

Purpose: return the custom object that ``state_dict`` should save for this module. There are no
explicit parameters beyond ``self``. The base implementation returns ``None``, but merely calling
the base implementation does not create an entry. When a subclass overrides this method,
``state_dict`` always writes ``<prefix>_extra_state``, even if the overridden getter returns
``None``. The return value can be any object supported by the serialization used for the checkpoint.

**Module.set_extra_state(state)**

.. code-block:: python

    Module.set_extra_state(state)

Purpose: restore the object previously returned by ``get_extra_state``.

- ``state``: The value stored under this module's ``<prefix>_extra_state`` key.
- Return value: the value returned by the setter is ignored; implementations conventionally return
  ``None`` after updating the module in place.

Overriding the setter makes the extra-state key required during loading. A missing key is included
in ``missing_keys``; it raises ``RuntimeError`` with ``strict=True`` and is returned with
``strict=False``. Exceptions raised by the setter become load errors even with ``strict=False``.
Conversely, if an input mapping supplies an extra-state key to a class that has not overridden the
setter, that key is reported as unexpected. A subclass that saves extra state should therefore
normally override both methods.

The following complete example saves and restores both a weight Parameter and an ``options``
dictionary.

.. code-block:: python

    import adnn
    import adnn.nn as nn

    class StatefulModule(nn.Module):
        def __init__(self, options=None):
            super().__init__()
            self.weight = nn.Parameter(adnn.tensor([1.0, 2.0]))
            self.options = {} if options is None else options

        def get_extra_state(self):
            return self.options

        def set_extra_state(self, state):
            self.options = state

        def forward(self, x):
            return x * self.weight

    source = StatefulModule({'mode': 'fast', 'use_cache': True})
    adnn.save(source.state_dict(), 'stateful_module.pt')

    restored = StatefulModule()
    restored.load_state_dict(adnn.load('stateful_module.pt'))

    assert restored.options == {'mode': 'fast', 'use_cache': True}
    assert restored.weight.detach().numpy().tolist() == [1.0, 2.0]

State Dictionary Hooks
----------------------

State-dictionary hooks customize checkpoint migration, filtering, and diagnostics. They run only
during ``state_dict`` and ``load_state_dict``; they are distinct from forward and backward hooks and
do not run during module computation or gradient propagation.

Register them with the following methods:

.. code-block:: python

    Module.register_state_dict_pre_hook(hook)
    Module.register_state_dict_post_hook(hook)
    Module.register_load_state_dict_pre_hook(hook)
    Module.register_load_state_dict_post_hook(hook)

Each method accepts one ``hook`` argument, a callable with the corresponding signature documented
below, and returns a ``RemovableHandle``. Call ``handle.remove()`` to unregister that hook.

For a module tree, saving proceeds in pre-order and finishes in post-order: run the current module's
state pre-hooks, save its local parameters, persistent buffers, and extra state, recursively save
each child, and then run the current module's state post-hooks. Loading likewise runs the current
module's load pre-hooks before copying local values, recursively loads each child, and runs its load
post-hooks after all descendants have loaded. Multiple hooks of the same kind on one module run in
registration order.

**State-dictionary pre-hook**

.. code-block:: python

    state_pre_hook(module, prefix, keep_vars)

Purpose: inspect or prepare a module immediately before its local state is saved.

- ``module``: The Module currently being saved.
- ``prefix``: The prefix applied to this module's keys; it is ``''`` for an unprefixed root module.
- ``keep_vars``: The Boolean value passed to ``state_dict``.

The hook should return ``None``; its return value is not used. It does not receive the destination
mapping, so use a state-dictionary post-hook when entries must be added, removed, or replaced.

**State-dictionary post-hook**

.. code-block:: python

    state_post_hook(module, state_dict, prefix, local_metadata)

Purpose: inspect or modify the destination after the current module and all of its descendants have
been saved.

- ``module``: The Module whose save operation has just completed.
- ``state_dict``: The shared destination mapping, including entries saved by descendants. Modify
  this mapping in place; use ``prefix`` to construct keys local to the current module.
- ``prefix``: The prefix applied to the current module's keys.
- ``local_metadata``: Metadata local to this save operation. adnn does not attach version metadata
  to state dictionaries, so this dictionary is empty during saving.

The hook must modify ``state_dict`` in place and return ``None``. Returning any non-``None`` value
raises ``RuntimeError``.

**Load-state-dictionary pre-hook**

.. code-block:: python

    load_pre_hook(module, state_dict, prefix, local_metadata, strict,
                  missing_keys, unexpected_keys, error_msgs)

Purpose: inspect or adjust input before the current module's local values are loaded, for example
to supply or rename legacy entries.

- ``module``: The Module currently being loaded.
- ``state_dict``: The mutable internal mapping used for loading this module. At the root, adnn
  makes a shallow copy of the caller's mapping before running hooks. Inserting, deleting, or
  replacing entries therefore affects loading without changing the caller's original mapping.
- ``prefix``: The prefix used to match keys for the current module and its descendants.
- ``local_metadata``: Metadata for this load operation. It contains
  ``assign_to_params_buffers=True`` when the outer call uses ``assign=True`` and is otherwise empty.
- ``strict``: The internal key-collection flag, which is ``True`` so that complete results can be
  collected even when the outer call uses ``strict=False``. The outer ``strict`` argument still
  controls the final missing/unexpected-key exception; this callback argument does not replace it.
- ``missing_keys``: The shared mutable list accumulating required keys that were not supplied.
- ``unexpected_keys``: The shared mutable list accumulating supplied keys that match no state.
- ``error_msgs``: The shared mutable list of load error messages that will be included in a
  ``RuntimeError`` if errors remain.

The hook should return ``None``; its return value is not used. Modify the provided mapping or lists
in place when adjustments are needed.

**Load-state-dictionary post-hook**

.. code-block:: python

    load_post_hook(module, incompatible_keys)

Purpose: inspect or adjust compatibility results after the current module and all of its
descendants have loaded.

- ``module``: The Module whose load operation has just completed.
- ``incompatible_keys``: An ``_IncompatibleKeys`` NamedTuple whose ``missing_keys`` and
  ``unexpected_keys`` fields are the shared mutable lists used to build the final result.

The hook must return ``None``; returning any non-``None`` value raises ``AssertionError``. Modify
the two lists in place rather than returning a replacement. These edits affect both the returned
result and the outer ``strict`` check: clearing both lists can suppress a strict
missing/unexpected-key error, while adding entries can cause one. They do not suppress independent
type, shape, copy, or setter errors.

**Registration and removal example**

.. code-block:: python

    import adnn.nn as nn

    model = nn.Sequential(nn.Linear(2, 1))
    events = []

    def before_save(module, prefix, keep_vars):
        events.append((prefix, keep_vars))

    handle = model.register_state_dict_pre_hook(before_save)
    model.state_dict(keep_vars=True)
    assert events == [('', True)]

    handle.remove()
    model.state_dict()
    assert len(events) == 1  # The removed hook is not called again.

Module Hook Management
======================

adnn provides a powerful module hook mechanism that allows users to insert custom logic during the forward and backward propagation of modules. The hook mechanism is a powerful tool for debugging, monitoring, and modifying network behavior.

Hook Types Overview
-------------------

adnn supports four types of module hooks, executed at different stages of forward and backward propagation:

.. list-table::
   :header-rows: 1
   :widths: 25 30 30 30

   * - Hook Type
     - Registration Method
     - Execution Timing
     - Modifiable Value
   * - Forward Pre-Hook
     - ``register_forward_pre_hook``
     - Called before ``forward`` method execution
     - Module input (``input``)
   * - Forward Hook
     - ``register_forward_hook``
     - Called after ``forward`` method execution
     - Module output (``output``)
   * - Full Backward Pre-Hook
     - ``register_full_backward_pre_hook``
     - Called after gradients are ready for all differentiable outputs involved in the current backward pass, before ``grad_input`` is computed
     - Output gradients (``grad_output``)
   * - Full Backward Hook
     - ``register_full_backward_hook``
     - Called after the module's input gradients are computed, before they propagate to preceding layers
     - Input gradients (``grad_input``)

Hook Execution Order
~~~~~~~~~~~~~~~~~~~~

Hook execution order during forward propagation:

.. code-block:: text

    register_forward_pre_hook → forward → register_forward_hook

Hook execution order during backward propagation:

.. code-block:: text

    register_full_backward_pre_hook → (compute grad_input) → register_full_backward_hook

Hook Registration Options
~~~~~~~~~~~~~~~~~~~~~~~~~

All four registration methods accept ``prepend``. Hooks run in registration order by default;
``prepend=True`` inserts a hook before the hooks already registered. Removal through the returned
handle preserves the remaining order.

Forward pre-hooks and forward hooks also accept ``with_kwargs``:

.. code-block:: python

    # Default signatures
    pre_hook(module, args)
    forward_hook(module, args, output)

    # with_kwargs=True
    pre_hook(module, args, kwargs)
    forward_hook(module, args, kwargs, output)

A kwargs-aware pre-hook must return ``None`` or ``(new_args, new_kwargs)``. A kwargs-aware
forward hook retains the usual ``None`` or modified-output return convention.

Only forward hooks accept ``always_call``. If module execution raises an exception, each not-yet-run
hook with ``always_call=True`` runs once, while not-yet-run ordinary forward hooks are skipped.
Always-called hooks that already ran are not run again. If ``forward`` did not produce an output,
``output`` is ``None``; if a later hook failed, the current output is passed. An exception raised by
an always-called hook in this path emits a warning and does not replace the original module exception.

The backward hook chain is snapshotted at each module call. Registering or removing backward hooks
after ``forward`` affects only subsequent module calls; it does not change the backward hook chain
in an existing computation graph.

Forward Pre-Hook (register_forward_pre_hook)
--------------------------------------------

**Purpose**:

- Modify or inspect input data before the module's forward computation
- Implement input preprocessing, data validation, or debug information printing
- Commonly used for dynamically adjusting input ranges, adding noise, or recording intermediate states

**Hook Function Signature**:

.. code-block:: python

    hook(module, input) -> None or modified input

**Parameters**:

- ``module``: The module instance being called
- ``input``: A tuple containing all positional arguments, even when there is only one. Non-Tensor
  arguments are preserved, while keyword arguments are excluded. With ``with_kwargs=True``,
  ``kwargs`` is passed separately as a dictionary

**Return Value**:

- ``None``: Indicates no modification to input; continue execution with the current input
- ``Tensor`` or ``tuple``: In the default mode, replaces the current positional arguments. A Tensor
  is wrapped in a one-element tuple. With ``with_kwargs=True``, the hook must instead return
  ``None`` or ``(new_args, new_kwargs)``

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Define forward pre-hook: print input information
    def print_input_hook(module, input):
        print(f"Input shape for module {module._get_name()}: {input[0].shape}")
        return None  # Do not modify input

    # Define forward pre-hook: modify input
    def double_input_hook(module, input):
        # Multiply input by 2
        return (input[0] * 2,)

    # Create linear layer and register hooks
    linear = nn.Linear(10, 5)
    handle1 = linear.register_forward_pre_hook(print_input_hook)
    handle2 = linear.register_forward_pre_hook(double_input_hook)

    # Forward propagation
    x = adnn.ones(2, 10)
    output = linear(x)  # Actually uses x * 2

    # Remove hooks
    handle1.remove()
    handle2.remove()

Forward Hook (register_forward_hook)
------------------------------------

**Purpose**:

- Modify or inspect output data after the module's forward computation
- Implement feature extraction, output monitoring, and debugging
- Commonly used for recording intermediate layer features and analyzing activation distributions

**Hook Function Signature**:

.. code-block:: python

    hook(module, input, output) -> None or modified output

**Parameters**:

- ``module``: The module instance being called
- ``input``: A tuple containing all positional arguments actually received by ``forward``
  
  - **Always a tuple**: Even for single-input modules, ``input`` is a tuple with one element: ``(input_tensor,)``
  - Multi-input modules: ``(input1, input2, ...)``; non-Tensor arguments are also preserved
  - Keyword arguments are excluded. With ``with_kwargs=True``, ``kwargs`` is passed separately as a dictionary
  - **Note**: If a forward pre-hook modified the input, this will be the modified version, not the original input
  
- ``output``: The current module output. The first forward hook receives the return value of
  ``forward``; subsequent hooks may receive the value modified by the preceding hook
  
  - Single-output modules: Usually a single Tensor
  - Multi-output modules: Preserves the current output structure, such as ``(output1, output2, ...)`` or a list

**Return Value**:

- ``None``: Indicates no modification; preserves the current output for the next hook or as the module return value
- Any non-``None`` value: Replaces the current output. Single-output modules usually return a Tensor;
  multi-output modules should return a complete structure compatible with subsequent computations

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Define forward hook: feature extractor
    class FeatureExtractor:
        def __init__(self):
            self.features = []
        
        def hook(self, module, input, output):
            self.features.append(output.clone())
            return None

    # Create model and register feature extraction hook
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

    extractor = FeatureExtractor()
    handle = model[0].register_forward_hook(extractor.hook)

    # Forward propagation
    x = adnn.randn(4, 784)
    output = model(x)

    # View extracted features
    print(f"First layer output shape: {extractor.features[0].shape}")

    # Remove hook
    handle.remove()

Full Backward Pre-Hook (register_full_backward_pre_hook)
--------------------------------------------------------

**Purpose**:

- Modify or inspect output gradients (``grad_output``) before computing the module's input gradients
- Implement gradient clipping, gradient scaling, or gradient monitoring
- Commonly used for preventing gradient explosion and adjusting gradient flow

**Hook Function Signature**:

.. code-block:: python

    hook(module, grad_output) -> None or modified grad_output

**Parameters**:

- ``module``: The module instance in backward propagation
- ``grad_output``: A gradient tuple aligned with all module output positions. The first hook receives
  the initial gradients; subsequent hooks may receive the version modified by the preceding hook
  
  - Single-output module: ``(grad_output_tensor,)``
  - Multi-output module: ``(grad_output1, grad_output2, ...)``
  - In the initial tuple, non-Tensor outputs, outputs that do not require gradients, and
    differentiable outputs not involved in the current backward pass all have ``None`` at their
    corresponding positions

**Return Value**:

- ``None``: Indicates no modification; the current ``grad_output`` is passed to subsequent hooks
  and used for gradient computation
- ``Tensor``, ``tuple``, or ``list``: Returns modified ``grad_output``. A single output may be
  returned directly as a Tensor. A tuple/list must contain one entry for every module output position
  
  **Important**: To leave an existing gradient unchanged, return its original value at that position.
  When a new gradient sequence is returned as a replacement, ``None`` at a differentiable output
  position is converted to a zero-gradient tensor with the same shape as the output. Non-Tensor and
  non-differentiable output positions are placeholders only; their returned values are not used for
  gradient replacement

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Define backward pre-hook: gradient clipping
    def clip_grad_hook(module, grad_output):
        # Clip gradients to prevent explosion
        clipped = tuple(
            g.clip(-1, 1) if g is not None else None 
            for g in grad_output
        )
        return clipped

    # Define backward pre-hook: print gradient information
    def print_grad_hook(module, grad_output):
        print(f"Output gradient shape: {grad_output[0].shape}")
        print(f"Output gradient value range: [{grad_output[0].min()}, {grad_output[0].max()}]")
        return None

    # Create linear layer and register hook
    linear = nn.Linear(10, 5)
    handle = linear.register_full_backward_pre_hook(clip_grad_hook)

    # Forward and backward propagation
    x = adnn.randn(2, 10)
    x.requires_grad = True
    output = linear(x)
    output.sum().backward()  # Gradients will be clipped to [-1, 1] range

    # Remove hook
    handle.remove()

Full Backward Hook (register_full_backward_hook)
------------------------------------------------

**Purpose**:

- Modify or inspect input gradients (``grad_input``) after the module's input gradients are computed
- Implement gradient monitoring, debugging, and visualization
- Commonly used for analyzing gradient flow and detecting vanishing or exploding gradients

**Hook Function Signature**:

.. code-block:: python

    hook(module, grad_input, grad_output) -> None or modified grad_input

**Parameters**:

- ``module``: The module instance in backward propagation
- ``grad_input``: A gradient tuple aligned with all positional inputs; keyword arguments are excluded.
  The first backward hook receives the computed initial gradients, while subsequent hooks may receive
  the current version modified by preceding hooks
  
  - Single-input module: ``(grad_input_tensor,)``
  - Multi-input module: ``(grad_input1, grad_input2, ...)``
  - Non-Tensor arguments are always ``None``
  - If at least one positional Tensor input requires gradients, every other positional Tensor input
    that does not require gradients is represented by a zero-gradient tensor of the same shape
  - If no positional Tensor input requires gradients, all positions are ``None``. Keyword-only
    Tensor inputs are not included in this tuple

- ``grad_output``: A gradient tuple aligned with all module output positions. Non-Tensor outputs and
  outputs that do not require gradients are always ``None``. A differentiable output not involved in
  the current backward pass is initially ``None``, but a backward pre-hook may replace that position
  
  - **Note**: If a backward pre-hook modified the gradients, this is the modified version, including
    zero gradients converted from per-position ``None`` values

**Return Value**:

- ``None``: Indicates no modification; preserves the current ``grad_input`` for the next hook or
  subsequent propagation
- ``tuple`` or ``list``: Returns modified ``grad_input``, with one entry for every positional input.
  After all hooks finish, the resulting gradients propagate to preceding layers. If no positional
  Tensor input requires gradients, the hook may only return ``None`` or a tuple whose entries are
  all ``None``; it cannot inject new input gradients
  
  **Important**: If you only want to modify some gradients, the returned tuple/list must contain
  **all** positional inputs. For positions you don't want to modify, return the current gradient
  value. Returning ``None`` for a position **cancels that input's numeric gradient contribution in
  the current backward pass**; no zero-gradient tensor is created
  
  .. note::
     If the input has no numeric gradient contribution in the current backward pass, that pass will not populate its ``.grad``. For inputs shared by multiple branches, gradients from other branches still accumulate normally.
     adnn and PyTorch behave consistently in this case: returning ``None`` for a position means no numeric gradient contribution, rather than creating a zero-gradient tensor.
     This differs from the per-position behavior of backward pre-hooks, which convert ``None`` at a differentiable output position into a zero-gradient tensor of the same shape.

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Define backward hook: gradient monitor
    class GradientMonitor:
        def __init__(self):
            self.gradients = []
        
        def hook(self, module, grad_input, grad_output):
            self.gradients.append({
                'module': module._get_name(),
                'grad_input': [g.clone() if g is not None else None for g in grad_input],
                'grad_output': [g.clone() if g is not None else None for g in grad_output]
            })
            return None

    # Create model and register gradient monitoring hooks
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

    monitor = GradientMonitor()
    for layer in model:
        layer.register_full_backward_hook(monitor.hook)

    # Forward and backward propagation
    x = adnn.randn(4, 784)
    x.requires_grad = True
    output = model(x)
    output.sum().backward()

    # View recorded gradient information
    for grad_info in monitor.gradients:
        print(f"Module: {grad_info['module']}")
        print(f"Input gradient shapes: {[g.shape if g is not None else None for g in grad_info['grad_input']]}")

Hook Registration and Removal
-----------------------------

**Registering Hooks**:

All hook registration methods return a ``RemovableHandle`` object that can be used to remove the hook later:

.. code-block:: python

    # Register hook and get handle
    handle = module.register_forward_hook(hook_function)
    
    # Remove hook using handle
    handle.remove()

**Using Context Managers**:

``RemovableHandle`` supports the context manager protocol, allowing automatic management of hook lifecycle using ``with`` statements:

.. code-block:: python

    with module.register_forward_hook(hook_function) as handle:
        # Hook is active within this scope
        output = module(input)
        # Hook is automatically removed when exiting the with block

**Managing Multiple Hooks**:

A module can register multiple hooks of the same type, which are executed in registration order:

.. code-block:: python

    def hook1(module, input):
        print("Hook 1")
        return None
    
    def hook2(module, input):
        print("Hook 2")
        return None
    
    module.register_forward_pre_hook(hook1)
    module.register_forward_pre_hook(hook2)
    
    # Execution order: hook1 -> hook2

Typical Application Scenarios
-----------------------------

**1. Feature Visualization**

Feature visualization is a common technique in deep learning to understand what patterns a neural network learns at different layers. By registering forward hooks on convolutional layers, you can capture and visualize intermediate feature maps.

**Use Cases**:

- Visualizing what features different convolutional filters detect (edges, textures, shapes)
- Debugging model behavior by inspecting intermediate representations
- Creating feature maps for research or presentation purposes

**Example**: Capturing and visualizing feature maps from a CNN (using real MNIST data)

.. code-block:: python

    import adnn.nn as nn
    from adnn.vision.datasets import EasyMNIST
    from adnn.utils import get_data_root
    import matplotlib.pyplot as plt

    # Load MNIST dataset
    print("Loading MNIST dataset...")
    train_dataset = EasyMNIST(root=get_data_root(), train=True, onehot_label=False)

    # Get a sample (handwritten digit image)
    sample_data, sample_label = train_dataset[0]
    print(f"Sample label: {int(sample_label)}")

    # Reshape flattened data back to 28x28 image
    sample_image = sample_data.reshape(28, 28)

    # Create a simple CNN for demonstration
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.fc = nn.Linear(32 * 28 * 28, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = self.relu(x)
            x = self.conv2(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)

    # Dictionary to store activations
    activations = {}

    def get_activation(name):
        """Create a hook function that saves activations"""
        def hook(module, input, output):
            # Detach to avoid saving computation graph
            activations[name] = output.detach()
        return hook

    # Create model and register hooks
    model = SimpleCNN()
    model.conv1.register_forward_hook(get_activation('conv1'))
    model.conv2.register_forward_hook(get_activation('conv2'))

    # Forward pass with MNIST sample
    # Reshape to [batch_size, channels, height, width]
    input_image = sample_image.unsqueeze(0).unsqueeze(0)  # [1, 1, 28, 28]
    output = model(input_image)

    # Now activations['conv1'] contains the feature maps from conv1 layer
    # Shape: [1, 16, 28, 28] - 16 feature maps of size 28x28
    print(f"Conv1 activations shape: {activations['conv1'].shape}")
    print(f"Model prediction: {output.argmax(dim=1).item()}")

    # Visualize the first 8 feature maps from conv1
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(activations['conv1'][0, i].numpy(), cmap='viridis')
        ax.set_title(f'Filter {i}')
        ax.axis('off')
    plt.suptitle('Conv1 Layer Feature Maps', fontsize=14)
    plt.tight_layout()
    plt.show()

**2. Gradient Checking**

Gradient checking is essential for debugging training issues. Invalid gradients (NaN or Inf values) can cause training to fail silently or produce unexpected results. By using backward hooks, you can monitor gradients in real-time during training.

**Use Cases**:

- Detecting gradient explosion or vanishing gradients early
- Identifying which layers produce invalid gradients
- Automatically stopping training or adjusting learning rate when issues occur

**Example**: Comprehensive gradient monitoring with automatic training stop

.. code-block:: python

    import adnn
    import adnn.nn as nn

    class GradientChecker:
        """A comprehensive gradient checker that monitors for various issues"""
        
        def __init__(self, threshold=1e3):
            self.threshold = threshold  # Threshold for gradient explosion
            self.has_nan_inf = False
            self.layer_stats = {}
        
        def hook(self, module, grad_input, grad_output):
            module_name = module._get_name()
            
            # Check for NaN or Inf in grad_output
            for i, g in enumerate(grad_output):
                if g is not None:
                    if adnn.isnan(g).any():
                        print(f"ERROR: NaN detected in {module_name} grad_output[{i}]")
                        self.has_nan_inf = True
                    if adnn.isinf(g).any():
                        print(f"ERROR: Inf detected in {module_name} grad_output[{i}]")
                        self.has_nan_inf = True
                    
                    # Check for gradient explosion
                    grad_norm = g.norm().item()
                    if grad_norm > self.threshold:
                        print(f"WARNING: Gradient explosion in {module_name}: norm={grad_norm:.2f}")
            
            # Check grad_input as well
            for i, g in enumerate(grad_input):
                if g is not None:
                    if adnn.isnan(g).any() or adnn.isinf(g).any():
                        print(f"ERROR: Invalid gradient in {module_name} grad_input[{i}]")
                        self.has_nan_inf = True
            
            # Store statistics
            self.layer_stats[module_name] = {
                'grad_output_norms': [g.norm().item() if g is not None else 0 for g in grad_output],
                'grad_input_norms': [g.norm().item() if g is not None else 0 for g in grad_input]
            }
            
            return None  # Don't modify gradients, just monitor

    # Usage in training
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

    checker = GradientChecker(threshold=100.0)
    
    # Register hooks on all layers
    for layer in model:
        layer.register_full_backward_hook(checker.hook)

    # Training loop with gradient checking
    for epoch in range(10):
        # ... forward pass ...
        # loss = criterion(output, target)
        # loss.backward()
        
        # Check if gradients are valid before optimizer step
        if checker.has_nan_inf:
            print(f"Epoch {epoch}: Stopping due to invalid gradients")
            break
        
        # optimizer.step()

**3. Weight Statistics Monitoring**

Monitoring weight statistics during training helps understand how the network is learning. Sudden changes in weight distribution can indicate issues like poor initialization, learning rate problems, or overfitting.

**Use Cases**:

- Tracking weight distribution changes over training epochs
- Detecting dead neurons (weights stuck at zero)
- Identifying potential overfitting (weights growing too large)
- Validating proper weight initialization

**Example**: Comprehensive weight and activation monitoring

.. code-block:: python

    import adnn
    import adnn.nn as nn

    class TrainingMonitor:
        """Monitor weights, biases, and activations during training"""
        
        def __init__(self):
            self.history = []
        
        def forward_hook(self, module, input, output):
            """Monitor forward pass statistics"""
            stats = {
                'module': module._get_name(),
                'input_mean': input[0].mean().item() if input[0] is not None else 0,
                'output_mean': output.mean().item(),
                'output_std': output.std().item()
            }
            
            # Monitor weights if available
            if hasattr(module, 'weight') and module.weight is not None:
                w = module.weight.data
                stats.update({
                    'weight_mean': w.mean().item(),
                    'weight_std': w.std().item(),
                    'weight_min': w.min().item(),
                    'weight_max': w.max().item(),
                    'dead_neurons': (w.abs() < 1e-6).sum().item()  # Near-zero weights
                })
            
            # Monitor bias if available
            if hasattr(module, 'bias') and module.bias is not None:
                b = module.bias.data
                stats.update({
                    'bias_mean': b.mean().item(),
                    'bias_std': b.std().item()
                })
            
            self.history.append(stats)
            
            # Print warnings for potential issues
            if stats.get('weight_std', 0) > 10:
                print(f"WARNING: {stats['module']} weights have high std: {stats['weight_std']:.2f}")
            if stats.get('dead_neurons', 0) > 0:
                print(f"INFO: {stats['module']} has {stats['dead_neurons']} dead neurons")
        
        def print_summary(self):
            """Print summary of monitored statistics"""
            print("\n=== Training Monitor Summary ===")
            for stats in self.history[-5:]:  # Show last 5 records
                print(f"\n{stats['module']}:")
                if 'weight_mean' in stats:
                    print(f"  Weight: mean={stats['weight_mean']:.4f}, std={stats['weight_std']:.4f}")
                if 'bias_mean' in stats:
                    print(f"  Bias: mean={stats['bias_mean']:.4f}, std={stats['bias_std']:.4f}")
                print(f"  Activation: mean={stats['output_mean']:.4f}, std={stats['output_std']:.4f}")

    # Usage example
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

    monitor = TrainingMonitor()
    
    # Register forward hooks on all linear layers
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            layer.register_forward_hook(monitor.forward_hook)

    # During training, statistics are automatically collected
    # After training, view the summary
    # monitor.print_summary()

Important Notes
---------------

1. **Hook Return Values**

   If a hook doesn't need to modify data, it should return ``None`` to preserve the current value.
   When modification is needed, follow the return-type and positional-alignment contract of that
   hook. Returning ``None`` does not undo modifications made by preceding hooks.

2. **Multi-Input/Multi-Output Module Handling**

   For modules with multiple inputs or outputs, forward arguments and backward gradients are aligned by position:

   - **Multi-input modules**: ``input`` and ``grad_input`` contain all positional inputs. Non-Tensor
     arguments are preserved in ``input`` and represented by ``None`` in ``grad_input``. Keyword
     arguments are excluded from both tuples
   - **Multi-output modules**: ``output`` preserves the current output structure, while
     ``grad_output`` is always a tuple aligned with every output position
   - **Important**:
     
     - Backward pre-hooks run after gradients are ready for all differentiable outputs involved in
       the current backward pass; outputs not involved in that pass are ``None``
     - Backward hooks run after gradient computation is complete for every positional Tensor input
       requiring gradients; they do not require every output to have a numeric gradient
     
     This gives hooks complete positional alignment; it does not imply that every position has a
     non-``None`` gradient
   
   When modifying backward gradients, return a complete tuple/list containing every position as
   required by the specific hook, even if you only modify some positions.

3. **Multiple Hooks Chain**

   A module can register multiple hooks of the same type. By default they form a call chain in
   registration order; ``prepend=True`` can change that order:

   - **Forward Pre-Hook Chain**
     
     - If a hook returns ``None``: The current input is preserved and passed to the next hook;
       modifications made by preceding hooks are not undone
     - If a hook returns non-``None``: That return value replaces the current input and is passed to the next hook
     - The current input after all hooks finish determines the final arguments passed to ``forward``
   
   - **Forward Hook Chain**
     
     - If a hook returns ``None``: The current output is preserved and passed to the next hook;
       modifications made by preceding hooks are not undone
     - If a hook returns non-``None``: That return value replaces the current output and is passed to the next hook
     - The current output after all hooks finish determines the module's final return value
   
   - **Backward Pre-Hook Chain**: Can modify ``grad_output``
     
     - The ``grad_output`` received by a hook may be the modified version from the previous hook
     - If a hook returns ``None``: The current ``grad_output`` is preserved and passed to the next hook
     - If a hook returns non-``None``: That return value replaces the current ``grad_output``
     - The current ``grad_output`` after all hooks finish is used to compute ``grad_input``
   
   - **Backward Hook Chain**: Can modify ``grad_input``
     
     - The first hook receives the computed ``grad_input``; subsequent hooks receive the current
       version, including modifications made by preceding hooks
     - The ``grad_output`` received by a hook may be the modified version from backward pre-hooks
     - If a hook returns ``None``: The current ``grad_input`` is preserved, without undoing earlier modifications
     - If a hook returns non-``None``: That return value replaces the current ``grad_input``
     - The current ``grad_input`` after all hooks finish is propagated to preceding layers

   .. code-block:: python

       # Multi-output module example
       class MultiOutputModule(nn.Module):
           def forward(self, x):
               return x * 2, x * 3  # Two outputs
       
       module = MultiOutputModule()
       
       def grad_hook(module, grad_input, grad_output):
           # grad_output is aligned with both output positions; an output not involved
           # in the current backward pass is None
           # The full hook runs when positional input gradients are ready; it does not
           # require both outputs to have numeric gradients
           print(f"Output gradient shapes: {[g.shape if g is not None else None for g in grad_output]}")
           return None
       
       module.register_full_backward_hook(grad_hook)

4. **Gradient Computation Flow**

   Understanding the gradient computation flow helps correctly use backward hooks:

   - **Backward pre-hooks** (``register_full_backward_pre_hook``): Called before ``grad_input`` computation. Modifying ``grad_output`` affects how gradients are computed for module inputs
   - **Backward hooks** (``register_full_backward_hook``): Called after ``grad_input`` computation. Modifying ``grad_input`` affects gradients propagated to previous layers

   .. code-block:: text

       Backward propagation flow:
       
       1. Output gradients arrive from upstream
       2. register_full_backward_pre_hook called (can modify grad_output)
       3. Compute grad_input using (possibly modified) grad_output
       4. register_full_backward_hook called (can modify grad_input)
       5. The final (possibly modified) grad_input is propagated to previous layers

5. **Hook Execution Conditions**

   Both kinds of backward hooks require at least one differentiable output of the module call to
   participate in the current backward pass. If there is no differentiable output, or no
   differentiable output participates in that pass, neither kind runs.

   Positional inputs not requiring gradients do not necessarily prevent execution: differentiable
   parameters or keyword-only Tensor inputs, for example, can make an output differentiable and
   trigger backward hooks. In this case, the full hook's ``grad_input`` may be empty or contain only
   ``None``. If no positional Tensor input requires gradients, return values cannot inject new input
   gradients.

6. **Performance Considerations**

   - Hooks add extra function call overhead. For production inference, remove all debugging and monitoring hooks
   - Avoid time-consuming operations in hooks, especially in training loops
   - When multiple hooks are registered on the same module, they execute sequentially, compounding the overhead

7. **Memory Management**

   - Saving tensor references in hooks may extend the computation graph's lifetime; be mindful of memory usage
   - Use ``.detach()`` when only the values are needed without the graph, and ``.detach().clone()``
     when an independent data copy is also required
   - Output-gradient copies cached by the hook scheduler are automatically cleaned up after backward propagation

8. **Interaction with Computational Graph**

   When modifying gradients in hooks, be aware of the computational graph:

   - Modified gradients flow into subsequent computations
   - For gradient clipping, ensure the operation doesn't break gradient flow
   - For gradient monitoring, use ``.detach()`` to avoid affecting the graph

   .. code-block:: python

       # Safe gradient clipping (preserves gradient flow)
       def safe_clip_hook(module, grad_output):
           clipped = tuple(
               g.clip(-1, 1) if g is not None else None 
               for g in grad_output
           )
           return clipped
       
       # Safe gradient monitoring (doesn't affect graph)
       def safe_monitor_hook(module, grad_input, grad_output):
           # Detach before storing to avoid memory leak
           stored_grads = [g.detach().clone() if g is not None else None 
                          for g in grad_output]
           # ... analyze stored_grads ...
           return None

Convolutional Networks
======================

Convolutional Neural Networks (CNNs) are one of the most important and widely used architectures in deep learning, particularly suitable for processing grid-structured data such as images, videos, and sequential data. adnn provides a complete set of convolutional network components, including 1D, 2D, and 3D convolution layers and pooling layers.

Convolution Layers
------------------

Convolution layers extract local feature patterns by sliding learnable kernels over the input. All three variants accept both unbatched input ``(C, *)`` and batched input ``(N, C, *)``, and return the corresponding output form:

.. list-table:: Convolution Layer Types
   :header-rows: 1
   :widths: 20 40 40

   * - Convolution Layer
     - Applicable Data Types
     - Typical Application Scenarios
   * - ``Conv1d``
     - 1D sequential data (N, C, L)
     - Audio processing, text sequences, time series
   * - ``Conv2d``
     - 2D image data (N, C, H, W)
     - Image classification, object detection, image segmentation
   * - ``Conv3d``
     - 3D volumetric data (N, C, D, H, W)
     - Video analysis, medical imaging, 3D reconstruction

``padding`` accepts a non-negative integer, a per-dimension tuple, or the strings ``'same'`` and ``'valid'``. With numeric padding, each spatial output size is ``floor((L_in + 2*p - d*(k-1) - 1)/s + 1)``. ``'same'`` requires unit stride and preserves every spatial dimension; ``'valid'`` applies no padding. Both ``in_channels`` and ``out_channels`` must be divisible by ``groups``.

``padding_mode`` can be ``'zeros'``, ``'reflect'``, ``'replicate'``, or ``'circular'``. Non-zero modes explicitly pad the input before applying a zero-padded convolution. Weights use Kaiming uniform initialization, and biases are initialized from the range determined by ``fan_in``.

Conv1d Layer
~~~~~~~~~~~~

**Purpose**:

- Process 1D sequential data such as audio waveforms, text sequences, and time series
- Capture local temporal dependencies and patterns
- Used for n-gram feature extraction in natural language processing

**Parameters**:

- ``in_channels``: Number of input channels
- ``out_channels``: Number of output channels (number of convolutional kernels)
- ``kernel_size``: Size of the convolutional kernel
- ``stride``: Convolution stride, default 1
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate, default 1
- ``groups``: Number of groups, default 1 (standard convolution)
- ``bias``: Whether to use bias, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Audio signal processing
    conv1d = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
    audio = adnn.randn(8, 1, 1000)  # batch=8, channels=1, samples=1000
    output = conv1d(audio)
    print(output.shape)  # [8, 16, 1000]

Conv2d Layer
~~~~~~~~~~~~

**Purpose**:

- Core component of CNN architecture for extracting local image features
- Hierarchical feature extraction from low-level edge features to high-level semantic features
- Supports standard convolution, grouped convolution, depthwise separable convolution, etc.

**Parameters**:

- ``in_channels``: Number of input channels (e.g., 3 for RGB images)
- ``out_channels``: Number of output channels
- ``kernel_size``: Convolutional kernel size (integer or tuple)
- ``stride``: Convolution stride, default 1
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate for increasing receptive field, default 1
- ``groups``: Number of groups, default 1
- ``bias``: Whether to use bias, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Standard image convolution
    conv2d = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
    image = adnn.randn(4, 3, 224, 224)  # batch=4, RGB, height=224, width=224
    output = conv2d(image)
    print(output.shape)  # [4, 64, 224, 224]

Conv3d Layer
~~~~~~~~~~~~

**Purpose**:

- Process 3D data such as videos and medical images (MRI, CT)
- Capture spatiotemporal features or 3D spatial features
- Simultaneously capture temporal and spatial correlations in video analysis

**Parameters**:

- ``in_channels``: Number of input channels
- ``out_channels``: Number of output channels
- ``kernel_size``: Convolutional kernel size (integer or triple tuple)
- ``stride``: Convolution stride, default 1
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate, default 1
- ``groups``: Number of groups, default 1
- ``bias``: Whether to use bias, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Video data processing
    conv3d = nn.Conv3d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
    video = adnn.randn(2, 3, 10, 64, 64)  # batch=2, RGB, frames=10, height=64, width=64
    output = conv3d(video)
    print(output.shape)  # [2, 16, 10, 64, 64]

Pooling Layers
--------------

Pooling layers are used to reduce the spatial dimensions of feature maps, decrease computational cost, and provide translation invariance. adnn provides three types of pooling operations: max pooling, average pooling, and adaptive pooling.

.. list-table:: Pooling Layer Types
   :header-rows: 1
   :widths: 20 40 40

   * - Pooling Layer
     - Operation Type
     - Characteristics
   * - ``MaxPool1d/2d/3d``
     - Maximum value in window
     - Preserves salient features, robust to noise
   * - ``AvgPool1d/2d/3d``
     - Average value in window
     - Smooth downsampling, preserves overall information
   * - ``AdaptiveMaxPool1d/2d/3d``
     - Adaptive max pooling
     - Auto-computes pooling parameters, fixed output size
   * - ``AdaptiveAvgPool1d/2d/3d``
     - Adaptive average pooling
     - Auto-computes pooling parameters, fixed output size

Max Pooling Layers
~~~~~~~~~~~~~~~~~~

Max pooling layers select the maximum value in each window. Standard max pooling uses negative infinity for explicit boundary padding. With ``return_indices=True``, it returns ``(output, indices)``; each index is flattened over the spatial dimensions of one ``(N, C)`` sample and excludes batch and channel offsets.

``ceil_mode=True`` uses ceiling-based output sizes and permits trailing windows to extend beyond the input. Windows whose starts lie in the trailing padding are discarded. All standard pooling layers accept unbatched inputs, and their window parameters accept integers or lists/tuples of the appropriate length.

Standard Max Pooling
^^^^^^^^^^^^^^^^^^^^

MaxPool1d Layer
++++++++++++++++

**Purpose**:

- Apply 1D max pooling to sequence data, selecting the maximum value within the sliding window
- Reduce sequence dimensionality while preserving the most salient features
- Provide translation invariance for time series and sequential data

**Parameters**:

- ``kernel_size``: Pooling window size
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate, default 1
- ``return_indices``: Whether to return the indices of maximum values, default False
- ``ceil_mode``: Whether to use ceiling for output length calculation, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Sequence data downsampling
    maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
    features = adnn.randn(4, 16, 100)  # batch=4, channels=16, length=100
    output = maxpool(features)
    print(output.shape)  # [4, 16, 50]

MaxPool2d Layer
++++++++++++++++

**Purpose**:

- Preserve the most salient features by selecting the maximum value in local regions
- Provide translation invariance
- Significantly reduce spatial dimensions and subsequent layer computational complexity

**Parameters**:

- ``kernel_size``: Pooling window size
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate, default 1
- ``return_indices``: Whether to return the indices of maximum values, default False
- ``ceil_mode``: Whether to use ceiling for output size calculation, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Standard image downsampling
    maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
    features = adnn.randn(4, 64, 224, 224)
    output = maxpool(features)
    print(output.shape)  # [4, 64, 112, 112]

MaxPool3d Layer
++++++++++++++++

**Purpose**:

- Apply 3D max pooling for volumetric data such as video and medical images
- Reduce 3D spatial dimensions while preserving the most salient spatiotemporal features
- Provide 3D translation invariance

**Parameters**:

- ``kernel_size``: Pooling window size (can be int or tuple of depth, height, width)
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``dilation``: Dilation rate, default 1
- ``return_indices``: Whether to return the indices of maximum values, default False
- ``ceil_mode``: Whether to use ceiling for output size calculation, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Video data downsampling
    maxpool = nn.MaxPool3d(kernel_size=2, stride=2)
    features = adnn.randn(4, 3, 16, 64, 64)  # batch=4, channels=3, frames=16, height=64, width=64
    output = maxpool(features)
    print(output.shape)  # [4, 3, 8, 32, 32]

Adaptive Max Pooling
^^^^^^^^^^^^^^^^^^^^

Adaptive max pooling derives each window directly from the input and output sizes. Along each spatial dimension, output ``i`` uses ``start = floor(i * L_in / L_out)`` and ``end = ceil((i + 1) * L_in / L_out)``. These bounds are not equivalent to imposing one fixed kernel size and stride. ``output_size`` accepts an integer or a list/tuple of the appropriate length; in 2D and 3D, an entry may be ``None`` to inherit that input dimension.

AdaptiveMaxPool1d Layer
++++++++++++++++++++++++

**Purpose**:

- Apply 1D adaptive max pooling to sequence data
- Preserve the most salient features in sequences while mapping to fixed length
- Suitable for sequence tasks requiring preservation of maximum value information

**Parameters**:

- ``output_size``: Output sequence length
- ``return_indices``: Whether to return the indices of maximum values, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Adaptive max pooling
    adaptive_pool = nn.AdaptiveMaxPool1d(output_size=10)
    features = adnn.randn(4, 16, 50)
    output = adaptive_pool(features)
    print(output.shape)  # [4, 16, 10]

AdaptiveMaxPool2d Layer
++++++++++++++++++++++++

**Purpose**:

- Apply 2D adaptive max pooling to image data
- Preserve the most salient features in local regions
- Suitable for vision tasks requiring preservation of spatial maximum value information

**Parameters**:

- ``output_size``: Output size; an integer or an (H, W) list/tuple, with optional None entries that preserve input dimensions
- ``return_indices``: Whether to return the indices of maximum values, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Adaptive max pooling
    adaptive_pool = nn.AdaptiveMaxPool2d(output_size=(7, 7))
    features = adnn.randn(4, 64, 224, 224)
    output = adaptive_pool(features)
    print(output.shape)  # [4, 64, 7, 7]

AdaptiveMaxPool3d Layer
++++++++++++++++++++++++

**Purpose**:

- Apply 3D adaptive max pooling to 3D data
- Preserve the most salient features in 3D space
- Suitable for video analysis, medical images, and other 3D data processing

**Parameters**:

- ``output_size``: Output size; an integer or a (D, H, W) list/tuple, with optional None entries that preserve input dimensions
- ``return_indices``: Whether to return the indices of maximum values, default False

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # 3D adaptive max pooling
    adaptive_pool = nn.AdaptiveMaxPool3d(output_size=(4, 7, 7))
    features = adnn.randn(4, 32, 16, 64, 64)
    output = adaptive_pool(features)
    print(output.shape)  # [4, 32, 4, 7, 7]

Average Pooling Layers
~~~~~~~~~~~~~~~~~~~~~~

Average pooling layers compute the mean of each window. With ``count_include_pad=True``, explicit zero padding contributes to the divisor; otherwise only real input elements are counted. Implicit trailing cells added solely to complete a ``ceil_mode`` window are not included in the divisor. The 2D and 3D interfaces also accept a non-zero ``divisor_override``; the 1D interface has no such parameter.

Standard Average Pooling
^^^^^^^^^^^^^^^^^^^^^^^^

AvgPool1d Layer
++++++++++++++++

**Purpose**:

- Apply 1D average pooling to sequence data, computing the average within the sliding window
- Provide smooth downsampling for sequential data
- Preserve overall statistical information

**Parameters**:

- ``kernel_size``: Pooling window size
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``ceil_mode``: Whether to use ceiling, default False
- ``count_include_pad``: Whether to include padding values in average calculation, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Smooth sequence downsampling
    avgpool = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
    features = adnn.randn(4, 16, 100)  # batch=4, channels=16, length=100
    output = avgpool(features)
    print(output.shape)  # [4, 16, 50]

AvgPool2d Layer
++++++++++++++++

**Purpose**:

- Provide smooth feature representation by computing the average of local regions
- More robust to noise compared to max pooling
- Preserve overall statistical information

**Parameters**:

- ``kernel_size``: Pooling window size
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``ceil_mode``: Whether to use ceiling, default False
- ``count_include_pad``: Whether to include padding values in average calculation, default True
- ``divisor_override``: Custom non-zero divisor for average computation, default None

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Smooth downsampling
    avgpool = nn.AvgPool2d(kernel_size=2, stride=2)
    features = adnn.randn(4, 64, 224, 224)
    output = avgpool(features)
    print(output.shape)  # [4, 64, 112, 112]

AvgPool3d Layer
++++++++++++++++

**Purpose**:

- Apply 3D average pooling for volumetric data such as video and medical images
- Provide smooth 3D downsampling while preserving overall spatiotemporal information
- More robust to noise compared to 3D max pooling

**Parameters**:

- ``kernel_size``: Pooling window size (can be int or tuple of depth, height, width)
- ``stride``: Pooling stride, defaults to kernel_size
- ``padding``: Padding size, default 0
- ``ceil_mode``: Whether to use ceiling, default False
- ``count_include_pad``: Whether to include padding values in average calculation, default True
- ``divisor_override``: Custom non-zero divisor for average computation, default None

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # 3D data smooth downsampling
    avgpool = nn.AvgPool3d(kernel_size=2, stride=2)
    features = adnn.randn(4, 32, 16, 64, 64)  # batch=4, channels=32, depth=16, height=64, width=64
    output = avgpool(features)
    print(output.shape)  # [4, 32, 8, 32, 32]

Adaptive Average Pooling
^^^^^^^^^^^^^^^^^^^^^^^^

Adaptive average pooling uses the same window bounds as adaptive max pooling and averages each region. All adaptive pooling variants support unbatched input. A zero-length output produces an empty tensor in the forward pass, but backward propagation through it is unsupported and raises an error, as in PyTorch.

AdaptiveAvgPool1d Layer
++++++++++++++++++++++++

**Purpose**:

- Apply 1D adaptive average pooling to sequence data
- Map sequences of arbitrary length to a specified fixed length
- Commonly used in the output layer of sequence models to unify dimensions of different length sequences

**Parameters**:

- ``output_size``: Output sequence length; an integer or a single-element list/tuple

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Map sequences of different lengths to fixed length 10
    adaptive_pool = nn.AdaptiveAvgPool1d(output_size=10)
    
    # Input sequence length 50
    features = adnn.randn(4, 16, 50)  # batch=4, channels=16, length=50
    output = adaptive_pool(features)
    print(output.shape)  # [4, 16, 10]
    
    # Input sequence length 100, output still 10
    features = adnn.randn(4, 16, 100)
    output = adaptive_pool(features)
    print(output.shape)  # [4, 16, 10]

AdaptiveAvgPool2d Layer
++++++++++++++++++++++++

**Purpose**:

- Apply 2D adaptive average pooling to image data
- Map feature maps of arbitrary sizes to a specified fixed size
- Commonly used at the end of CNNs to convert image features of different sizes to fixed dimensions

**Parameters**:

- ``output_size``: Output size; an integer or an (H, W) list/tuple, with optional None entries that preserve input dimensions

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    pool = nn.AdaptiveAvgPool2d(output_size=(7, None))
    features = adnn.randn(4, 64, 32, 24)
    output = pool(features)
    print(output.shape)  # (4, 64, 7, 24)

AdaptiveAvgPool3d Layer
++++++++++++++++++++++++

``output_size`` accepts an integer or a three-element list/tuple. An entry of ``None`` preserves the corresponding input dimension.

.. code-block:: python

    pool = nn.AdaptiveAvgPool3d(output_size=(4, 7, 7))
    features = adnn.randn(4, 32, 16, 64, 64)
    output = pool(features)
    print(output.shape)  # (4, 32, 4, 7, 7)

Functional Convolution, Pooling, and Padding
--------------------------------------------

``adnn.nn.functional`` provides ``conv1d/2d/3d``, standard and adaptive pooling functions corresponding to the modules above. They follow the same shape, padding, index, and boundary rules and are useful when no module state is needed.

``pad(input, pad, mode='constant', value=None)`` is also available independently. ``pad`` contains ``(left, right)`` pairs starting from the last dimension. Constant mode fills with zero by default and accepts negative widths for cropping. ``reflect``, ``replicate``, and ``circular`` require non-negative widths and do not accept ``value``. Each reflect width must be smaller than its input dimension; each circular width must not exceed it.

.. code-block:: python

    import adnn
    from adnn.nn import functional as F

    # Unbatched convolution returns an unbatched result
    x = adnn.randn(3, 8, 8)
    weight = adnn.randn(4, 3, 3, 3)
    y = F.conv2d(x, weight, padding='same')
    print(y.shape)  # (4, 8, 8)

    # Pad both sides of the last two dimensions
    padded = F.pad(x, (1, 1, 1, 1))
    print(padded.shape)  # (3, 10, 10)

MNIST Handwritten Digit Recognition Example
-------------------------------------------

Below is a complete CNN model example for MNIST handwritten digit recognition, including full training and inference workflows:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    import adnn.optim as opt
    from adnn.vision.datasets import MNIST
    from adnn.vision import transforms
    from adnn.utils.data import DataLoader
    from adnn import cuda

    class MNISTNet(nn.Module):
        """MNIST Handwritten Digit Recognition Network"""
        
        def __init__(self):
            super().__init__()
            # Feature extraction layers
            self.features = nn.Sequential(
                # First convolution: 1@28x28 -> 32@28x28
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),  # 32@14x14
                
                # Second convolution: 32@14x14 -> 64@14x14
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),  # 64@7x7
            )
            
            # Classifier
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 10)
            )
            
            # Loss function
            self.loss_func = nn.CrossEntropyLoss()
        
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
        
        def train_step(self, inputs, targets):
            """Single training step"""
            outputs = self.forward(inputs)
            loss = self.loss_func(outputs, targets)
            self.optimizer.zero_grad(True)
            loss.backward()
            self.optimizer.step()
            return loss
        
        def evaluate(self, dataloader, device):
            """Evaluate model performance"""
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in dataloader:
                img_tensors, target_tensors = batch
                # Move data to device
                img_tensors = img_tensors.to(device)
                target_tensors = target_tensors.to(device)
                
                outputs = self.forward(img_tensors)
                
                # Compute loss
                loss = self.loss_func(outputs, target_tensors)
                total_loss += loss.item()
                
                # Compute accuracy
                predicted = outputs.argmax(dim=1)
                total += target_tensors.size(0)
                correct += (predicted == target_tensors).sum().item()
            
            accuracy = correct / total
            avg_loss = total_loss / len(dataloader)
            return accuracy, avg_loss


    def main():
        """Main function: complete training and inference workflow"""
        print("MNIST Handwritten Digit Recognition CNN Example")
        
        # Check CUDA availability
        CUDA_AVAILABLE = cuda.CUPY_AVAILABLE
        device = 'cuda' if CUDA_AVAILABLE else 'cpu'
        print(f"Using device: {device}")
        
        # 1. Data preparation
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # Mean and std for MNIST
        ])
        
        # Load datasets
        train_dataset = MNIST(root='./data', train=True, transform=transform)
        test_dataset = MNIST(root='./data', train=False, transform=transform)
        
        # Create data loaders (batch size 256 for better efficiency)
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
        
        # 2. Create model and move to device
        model = MNISTNet()
        model.to(device)
        print(f"Model structure:\n{model}")
        
        # Initialize optimizer (after moving model to device)
        model.optimizer = opt.Adam(model.parameters(), lr=0.001)
        
        # 3. Train model
        num_epochs = 5
        print(f"\nStarting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0
            for batch_idx, (images, labels) in enumerate(train_loader):
                # Move data to device
                images = images.to(device)
                labels = labels.to(device)
                
                loss = model.train_step(images, labels)
                train_loss += loss.item()
                
                if batch_idx % 50 == 0:
                    print(f"Epoch [{epoch+1}/{num_epochs}], "
                          f"Batch [{batch_idx}/{len(train_loader)}], "
                          f"Loss: {loss.item():.4f}")
            
            # Evaluation phase
            model.eval()
            test_accuracy, test_loss = model.evaluate(test_loader, device)
            avg_train_loss = train_loss / len(train_loader)
            
            print(f"Epoch [{epoch+1}/{num_epochs}] completed: "
                  f"Train Loss: {avg_train_loss:.4f}, "
                  f"Test Loss: {test_loss:.4f}, "
                  f"Test Accuracy: {test_accuracy*100:.2f}%")
        
        # 4. Inference demonstration
        print("\nInference demonstration:")
        model.eval()
        
        # Get a batch of test data
        test_images, test_labels = next(iter(test_loader))
        # Move data to device
        test_images = test_images.to(device)
        test_labels = test_labels.to(device)
        
        # Forward propagation
        with adnn.no_grad():
            outputs = model(test_images[:5])
            predictions = outputs.argmax(dim=1)
        
        print(f"Predictions: {predictions.tolist()}")
        print(f"True labels: {test_labels[:5].tolist()}")
        print(f"Prediction accuracy: {(predictions == test_labels[:5]).sum().item() / 5 * 100:.2f}%")

    if __name__ == "__main__":
        main()

CIFAR-10 Image Classification Example
-------------------------------------

Below is a complete CNN model example for CIFAR-10 image classification, including full training and inference workflows:

.. code-block:: python

    import adnn
    import adnn.nn as nn
    import adnn.optim as opt
    from adnn.vision.datasets import CIFAR10
    from adnn.vision import transforms
    from adnn.utils.data import DataLoader
    from adnn import cuda

    class CIFAR10Net(nn.Module):
        """CIFAR-10 Image Classification Network (Simplified)"""
        
        def __init__(self):
            super().__init__()
            # Feature extraction layers (simplified, fewer conv layers)
            self.features = nn.Sequential(
                # First layer: 3@32x32 -> 32@16x16
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(0.25),
                
                # Second layer: 32@16x16 -> 64@8x8
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(0.25),
                
                # Third layer: 64@8x8 -> 128@4x4
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout(0.25),
            )
            
            # Classifier
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 10)
            )
            
            # Loss function
            self.loss_func = nn.CrossEntropyLoss()
        
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
        
        def train_step(self, inputs, targets):
            """Single training step"""
            outputs = self.forward(inputs)
            loss = self.loss_func(outputs, targets)
            self.optimizer.zero_grad(True)
            loss.backward()
            self.optimizer.step()
            return loss
        
        def evaluate(self, dataloader, device):
            """Evaluate model performance"""
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in dataloader:
                img_tensors, target_tensors = batch
                # Move data to device
                img_tensors = img_tensors.to(device)
                target_tensors = target_tensors.to(device)
                
                outputs = self.forward(img_tensors)
                
                # Compute loss
                loss = self.loss_func(outputs, target_tensors)
                total_loss += loss.item()
                
                # Compute accuracy
                predicted = outputs.argmax(dim=1)
                total += target_tensors.size(0)
                correct += (predicted == target_tensors).sum().item()
            
            accuracy = correct / total
            avg_loss = total_loss / len(dataloader)
            return accuracy, avg_loss


    def main():
        """Main function: complete training and inference workflow"""
        print("CIFAR-10 Image Classification CNN Example")
        
        # Check CUDA availability
        CUDA_AVAILABLE = cuda.CUPY_AVAILABLE
        device = 'cuda' if CUDA_AVAILABLE else 'cpu'
        print(f"Using device: {device}")
        
        # 1. Data preparation
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize RGB channels
        ])
        
        # Load datasets
        train_dataset = CIFAR10(root='./data', train=True, transform=transform)
        test_dataset = CIFAR10(root='./data', train=False, transform=transform)
        
        # Create data loaders (batch size 512 for better efficiency)
        train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

        # 2. Create model and move to device
        model = CIFAR10Net()
        model.to(device)
        print(f"Model structure:\n{model}")

        # Initialize optimizer (after moving model to device)
        model.optimizer = opt.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

        # 3. Train model
        num_epochs = 5
        print(f"\nStarting training for {num_epochs} epochs...")
        
        best_accuracy = 0.0
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0
            for batch_idx, (images, labels) in enumerate(train_loader):
                # Move data to device
                images = images.to(device)
                labels = labels.to(device)
                
                loss = model.train_step(images, labels)
                train_loss += loss.item()
                
                if batch_idx % 50 == 0:
                    print(f"Epoch [{epoch+1}/{num_epochs}], "
                          f"Batch [{batch_idx}/{len(train_loader)}], "
                          f"Loss: {loss.item():.4f}")
            
            # Evaluation phase
            model.eval()
            test_accuracy, test_loss = model.evaluate(test_loader, device)
            avg_train_loss = train_loss / len(train_loader)
            
            print(f"Epoch [{epoch+1}/{num_epochs}] completed: "
                  f"Train Loss: {avg_train_loss:.4f}, "
                  f"Test Loss: {test_loss:.4f}, "
                  f"Test Accuracy: {test_accuracy*100:.2f}%")
            
            # Save best model
            if test_accuracy > best_accuracy:
                best_accuracy = test_accuracy
                print(f"  -> Best model updated! Accuracy: {best_accuracy*100:.2f}%")
        
        print(f"\nTraining completed! Best test accuracy: {best_accuracy*100:.2f}%")
        
        # 4. Inference demonstration
        print("\nInference demonstration:")
        model.eval()
        
        # Get a batch of test data
        test_images, test_labels = next(iter(test_loader))
        # Move data to device
        test_images = test_images.to(device)
        test_labels = test_labels.to(device)
        
        # Class names
        classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Forward propagation
        with adnn.no_grad():
            outputs = model(test_images[:5])
            predictions = outputs.argmax(dim=1)
        
        print(f"Predicted classes: {[classes[p] for p in predictions.tolist()]}")
        print(f"True classes: {[classes[t] for t in test_labels[:5].tolist()]}")
        print(f"Prediction accuracy: {(predictions == test_labels[:5]).sum().item() / 5 * 100:.2f}%")

    if __name__ == "__main__":
        main()

CNN Design Guidelines
---------------------

1. **Receptive Field Design**:
   
   - Stack multiple small convolutional kernels (e.g., 3x3) instead of large kernels to reduce parameters while maintaining the same receptive field
   - Use dilated convolution to increase receptive field without adding parameters

2. **Downsampling Strategy**:
   
   - Use pooling layers (MaxPool/AvgPool) or convolutions with stride > 1 for downsampling
   - Downsampling gradually reduces feature map size and increases feature channels to extract higher-level features

3. **Normalization and Regularization**:
   
   - Using BatchNorm after convolutional layers can accelerate training and improve model stability
   - Use Dropout to prevent overfitting

4. **Activation Function Selection**:
   
   - ReLU is the most commonly used activation function, computationally simple and effective for mitigating vanishing gradients
   - LeakyReLU or GELU may perform better in deep networks

Transformer
===========

Transformer is a deep learning architecture based on attention mechanisms, originally designed for natural language processing tasks but now widely applied in computer vision, speech recognition, and other fields. adnn provides complete Transformer components compatible with PyTorch interfaces.

Transformer Architecture Overview
---------------------------------

Transformer consists of two parts: Encoder and Decoder:

- **Encoder**: Encodes the input sequence into a continuous representation (memory)
- **Decoder**: Generates output sequences autoregressively based on the encoder's output and previously generated target sequences

.. code-block:: text

    Input Sequence → [Encoder] → Memory → [Decoder] → Output Sequence
                          ↑_____________↓
                           Cross Attention

MultiheadAttention Mechanism
----------------------------

Multi-head attention is the core component of Transformer, allowing the model to simultaneously attend to information from different representation subspaces.

**Principle**:

Multi-head attention projects Query, Key, and Value inputs into multiple subspaces (heads), computes attention independently in each subspace, then concatenates the results and projects again:

.. code-block:: text

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W^O
    where head_i = Attention(Q @ W_i^Q, K @ W_i^K, V @ W_i^V)
    
    Attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V

**Purpose**:

- Capture dependencies between different positions in sequences
- Self-attention mechanism allows each position to attend to all positions in the sequence
- Multi-head design enables the model to attend to different types of information

**Parameters**:

- ``embed_dim``: Input and output dimension
- ``num_heads``: Number of attention heads, must divide embed_dim evenly
- ``dropout``: Dropout probability for attention weights, default 0.0
- ``bias``: Whether to use bias, default True
- ``add_bias_kv``: Whether to add learnable bias to key and value, default False
- ``add_zero_attn``: Whether to add zero vectors at the end of key and value sequences, default False
- ``kdim``: Key dimension, default None (uses embed_dim)
- ``vdim``: Value dimension, default None (uses embed_dim)
- ``batch_first``: Whether input format is (batch, seq, feature), default False

**Forward Parameters**:

- ``query``, ``key``, ``value``: Input tensors, shape depends on batch_first
- ``attn_mask``: Attention mask supporting only 2D (tgt_len, src_len) or 3D (batch*num_heads, tgt_len, src_len); Boolean True blocks attention and floating values are added to scores
- ``key_padding_mask``: Boolean or floating key padding mask with shape (batch, src_len), or (src_len,) for unbatched input
- ``is_causal``: Causal-structure hint, default False; True requires an explicit attn_mask
- ``need_weights``: Whether to return attention weights, default True; False returns None
- ``average_attn_weights``: Whether to average attention weights across heads, default True

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Create multi-head attention layer
    mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)

    # Input tensors
    batch_size, seq_len, embed_dim = 2, 10, 512
    query = adnn.randn(batch_size, seq_len, embed_dim)
    key = adnn.randn(batch_size, seq_len, embed_dim)
    value = adnn.randn(batch_size, seq_len, embed_dim)

    # Forward propagation
    output, attn_weights = mha(query, key, value)
    print(f"Output shape: {output.shape}")  # [2, 10, 512]
    print(f"Attention weights shape: {attn_weights.shape}")  # [2, 10, 10] (averaged over heads by default)

**Using Masks Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)

    batch_size, seq_len, embed_dim = 2, 10, 512
    query = adnn.randn(batch_size, seq_len, embed_dim)
    key = adnn.randn(batch_size, seq_len, embed_dim)
    value = adnn.randn(batch_size, seq_len, embed_dim)

    # Causal mask (for autoregressive models); is_causal=True requires an explicit mask
    attn_mask = nn.Transformer.generate_square_subsequent_mask(seq_len)
    output, attn_weights = mha(
        query, key, value, attn_mask=attn_mask, is_causal=True
    )

    # Custom attention mask (2D)
    attn_mask = adnn.zeros(seq_len, seq_len)
    attn_mask[0, 5:] = float('-inf')  # Position 0 cannot attend to positions 5 and beyond
    output, _ = mha(query, key, value, attn_mask=attn_mask)

    # Key padding mask (ignore padding positions)
    key_padding_mask = adnn.zeros(batch_size, seq_len)
    key_padding_mask[0, 8:] = float('-inf')  # Positions 8+ in sample 0 are padding
    output, _ = mha(query, key, value, key_padding_mask=key_padding_mask)

Transformer Encoder
-------------------

The encoder consists of multiple identical encoder layers stacked together. Each encoder layer contains:

1. **Multi-head self-attention**: Processes relationships within the input sequence
2. **Feed-forward network**: Applies non-linear transformations independently to each position
3. **Residual connections and layer normalization**: Stabilizes training

**Two Normalization Modes**:

- **Post-LN** (default): Execute sublayer first, then normalize (original Transformer paper)
- **Pre-LN**: Normalize first, then execute sublayer (more stable training)

**Components**:

- ``TransformerEncoderLayer``: Single encoder layer
- ``TransformerEncoder``: Complete encoder composed of N encoder layers; is_causal=None enables exact causal-mask detection

adnn never performs nested-tensor conversion. ``enable_nested_tensor`` stores only the configuration, and ``use_nested_tensor`` is always False.

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Create encoder layer
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=512, nhead=8, dim_feedforward=2048, 
        dropout=0.1, batch_first=True
    )

    # Create encoder (6 layers)
    encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

    # Input sequence (batch=2, seq_len=10, d_model=512)
    src = adnn.randn(2, 10, 512)
    
    # Forward propagation
    output = encoder(src)
    print(f"Encoder output shape: {output.shape}")  # [2, 10, 512]

Transformer Decoder
-------------------

The decoder consists of multiple identical decoder layers stacked together. Each decoder layer contains:

1. **Masked multi-head self-attention**: Prevents attending to future positions (autoregressive)
2. **Cross-attention**: Attends to encoder output (memory)
3. **Feed-forward network**: Non-linear transformation
4. **Residual connections and layer normalization**

**Components**:

- ``TransformerDecoderLayer``: Single decoder layer
- ``TransformerDecoder``: Complete decoder composed of N decoder layers; tgt_is_causal=None enables exact causal-mask detection, while memory_is_causal controls the cross-attention causal hint

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Create decoder layer
    decoder_layer = nn.TransformerDecoderLayer(
        d_model=512, nhead=8, dim_feedforward=2048,
        dropout=0.1, batch_first=True
    )

    # Create decoder (6 layers)
    decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)

    # Target sequence (batch=2, tgt_len=20, d_model=512)
    tgt = adnn.randn(2, 20, 512)
    
    # Encoder output (batch=2, src_len=10, d_model=512)
    memory = adnn.randn(2, 10, 512)
    
    # Forward propagation
    output = decoder(tgt, memory)
    print(f"Decoder output shape: {output.shape}")  # [2, 20, 512]

Complete Transformer Model
--------------------------

adnn provides a complete Transformer model containing both encoder and decoder.

**Parameters**:

- ``d_model``: Model dimension, default 512
- ``nhead``: Number of attention heads, default 8
- ``num_encoder_layers``: Number of encoder layers, default 6
- ``num_decoder_layers``: Number of decoder layers, default 6
- ``dim_feedforward``: Feed-forward network dimension, default 2048
- ``dropout``: Dropout probability, default 0.1
- ``activation``: String 'relu' or 'gelu', or a custom unary callable, default functional.relu
- ``batch_first``: Input format, default False
- ``bias``: Whether Linear, MultiheadAttention and LayerNorm layers learn additive biases, default True

After construction, all parameters with two or more dimensions are reset with Xavier uniform initialization. Use
``Transformer.generate_square_subsequent_mask(sz, device=None, dtype=None)`` to create a causal mask with a chosen device and dtype.

**Usage Example**:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    # Create Transformer model
    transformer = nn.Transformer(
        d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6,
        dim_feedforward=2048, dropout=0.1, batch_first=True
    )

    # Source sequence (batch=2, src_len=10, d_model=512)
    src = adnn.randn(2, 10, 512)
    
    # Target sequence (batch=2, tgt_len=20, d_model=512)
    tgt = adnn.randn(2, 20, 512)
    
    # Forward propagation
    output = transformer(src, tgt)
    print(f"Transformer output shape: {output.shape}")  # [2, 20, 512]

Machine Translation Example
---------------------------

Below is a complete machine translation model example demonstrating the use of Transformer in training and inference:

.. code-block:: python

    import adnn
    import adnn.nn as nn

    class TransformerTranslationModel(nn.Module):
        """Transformer Machine Translation Model"""
        
        def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, nhead=8, 
                     num_encoder_layers=6, num_decoder_layers=6, max_seq_len=100):
            super().__init__()
            self.d_model = d_model
            
            # Word embedding layers
            self.src_embedding = nn.Embedding(src_vocab_size, d_model)
            self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
            
            # Positional encoding (simplified as learnable parameters)
            self.pos_encoding = nn.Embedding(max_seq_len, d_model)
            
            # Transformer
            self.transformer = nn.Transformer(
                d_model=d_model, nhead=nhead,
                num_encoder_layers=num_encoder_layers,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=2048, dropout=0.1,
                batch_first=True
            )
            
            # Output projection
            self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        
        def forward(self, src, tgt, src_mask=None, tgt_mask=None):
            """Training forward propagation"""
            # Add positional encoding
            src_pos = adnn.arange(src.shape[1]).expand(src.shape[0], -1)
            tgt_pos = adnn.arange(tgt.shape[1]).expand(tgt.shape[0], -1)
            
            src_emb = self.src_embedding(src) + self.pos_encoding(src_pos)
            tgt_emb = self.tgt_embedding(tgt) + self.pos_encoding(tgt_pos)
            
            # Transformer forward propagation
            output = self.transformer(src_emb, tgt_emb, src_mask=src_mask, tgt_mask=tgt_mask)
            
            # Project to vocabulary dimension
            logits = self.output_proj(output)
            return logits
        
        def generate(self, src, max_len=50, start_token=1, end_token=2):
            """Inference: Autoregressive generation of translation results"""
            self.eval()
            
            # Encode source sequence
            src_pos = adnn.arange(src.shape[1]).expand(src.shape[0], -1)
            src_emb = self.src_embedding(src) + self.pos_encoding(src_pos)
            memory = self.transformer.encoder(src_emb)
            
            # Autoregressive generation
            tgt = adnn.full(src.shape[0], 1, fill_value=start_token, dtype=adnn.int64)
            
            for _ in range(max_len):
                # Generate causal mask (upper triangle is True, prevent attending to future positions)
                tgt_mask = adnn.full(tgt.shape[1], tgt.shape[1], fill_value=float('-inf'))
                tgt_mask = tgt_mask.triu(diagonal=1)  # Upper triangle (excluding diagonal) set to -inf
                
                # Decode
                tgt_pos = adnn.arange(tgt.shape[1]).expand(tgt.shape[0], -1)
                tgt_emb = self.tgt_embedding(tgt) + self.pos_encoding(tgt_pos)
                output = self.transformer.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
                
                # Predict next token
                logits = self.output_proj(output[:, -1, :])
                next_token = logits.argmax(dim=-1, keepdim=True)
                
                # Add to sequence
                tgt = adnn.concatenate([tgt, next_token], dim=1)
                
                # Check if end token is generated
                if (next_token == end_token).all():
                    break
            
            return tgt

    # Create model
    model = TransformerTranslationModel(
        src_vocab_size=10000, tgt_vocab_size=10000,
        d_model=512, nhead=8, num_encoder_layers=6
    )

    # Simulate training data
    src = adnn.randint(0, 10000, (2, 20))  # Source sequence
    tgt = adnn.randint(0, 10000, (2, 25))  # Target sequence

    # Training forward propagation
    logits = model(src, tgt)
    print(f"Training output shape: {logits.shape}")  # [2, 25, 10000]

    # Inference generation
    generated = model.generate(src, max_len=30)
    print(f"Generated sequence shape: {generated.shape}")

Differences Between Encoder and Decoder
---------------------------------------

.. list-table:: Encoder vs Decoder
   :header-rows: 1
   :widths: 25 35 40

   * - Characteristic
     - Encoder
     - Decoder
   * - **Attention Type**
     - Self-attention only
     - Self-attention + Cross-attention
   * - **Masking**
     - No mask (can see all input)
     - Causal mask (cannot see future positions)
   * - **Input**
     - Source sequence
     - Target sequence + Encoder output
   * - **Application Scenarios**
     - Text classification, sentiment analysis, feature extraction
     - Machine translation, text generation, summarization

Training and Inference Workflow
-------------------------------

**Training Phase**:

1. **Encoder** processes the entire source sequence to generate memory
2. **Decoder** receives the target sequence (teacher forcing) and encoder memory
3. Use causal mask to prevent decoder from attending to future positions
4. Compute loss and backpropagate

**Inference Phase**:

1. **Encoder** processes the source sequence to generate memory
2. **Decoder** generates autoregressively:
   
   - Start with start token
   - Generate next token based on previously generated tokens and encoder memory
   - Repeat until end token or maximum length

.. code-block:: text

    Training:
    Source: [I, love, you] ──→ Encoder ──→ Memory
    Target: [我, 爱, 你] ───→ Decoder ──→ Output
                                   ↑
                                   └── Memory (from Encoder)
    
    Inference:
    Source: [I, love, you] ──→ Encoder ──→ Memory
                                              ↓
    Generated: [我] ───────→ Decoder ──→ [爱]
       ↑                                      ↓
       └──────────────────────────────── [你]

Transformer Design Guidelines
-----------------------------

1. **Model Dimension Selection**:
   
   - ``d_model`` is typically 512 or 768, balancing model capacity and computational cost
   - ``num_heads`` should divide ``d_model`` evenly (e.g., 512/8=64)

2. **Layer Depth**:
   
   - Standard configuration is 6 encoder layers + 6 decoder layers
   - Encoder-only models (e.g., BERT) can use 12-24 layers
   - Decoder-only models (e.g., GPT) can use 12-96 layers

3. **Positional Encoding**:
   
   - Essential for Transformer as it has no inherent sequential information
   - Can use learnable positional embeddings or sinusoidal encoding
   - Some modern variants use Rotary Position Embedding (RoPE)

4. **Attention Mask Usage**:
   
   - ``src_mask``: Used when source sequence contains padding
   - ``tgt_mask``: Causal mask to prevent attending to future positions
   - ``memory_mask``: Controls which encoder positions decoder can attend to

5. **Optimization Tips**:
   
   - Use learning rate warmup to stabilize early training
   - Label smoothing can improve generalization

KAN Networks
============

Kolmogorov-Arnold Networks (KAN) are a novel neural network architecture that uses learnable B-spline activation functions instead of traditional fixed activation functions. KAN is based on the Kolmogorov-Arnold representation theorem, which proves that any multivariate continuous function can be represented as a composition of univariate continuous functions.

KAN Network Principles
----------------------

**Core Idea**

Traditional MLPs use fixed nonlinear activation functions (e.g., ReLU, Sigmoid):

.. math::

    \text{MLP: } x \mapsto \sum_i w_i \cdot \sigma(\text{activation}(x))

KAN uses learnable univariate functions to replace fixed activations:

.. math::

    \text{KAN: } x \mapsto \sum_i \phi_i(x_i) \cdot w_i

where :math:`\phi_i` are learnable B-spline functions.

**Dual-Path Computation**

KANLinear layer contains two computation paths:

1. **Base Function Path**: Uses fixed activation functions (e.g., SiLU) to provide basic nonlinearity
2. **Spline Path**: Uses learnable B-spline functions to provide flexible nonlinear transformations

.. code-block:: text

    Input x
        │
        ├──→ [Base Path] ──→ SiLU(x) @ base_weight ────────┐
        │                                                  ├──→ Add ──→ Output
        └──→ [Spline Path] ─→ B-splines(x) @ spline_weight ┘

**B-Spline Basis Functions**

B-splines are piecewise polynomial functions with local support and smoothness. KAN uses the de Boor recursive formula to compute B-spline basis functions.

**Order vs. Degree**

B-spline "order" (k) is different from polynomial "degree":

- **Order (k)**: The recursive order of B-spline, determines complexity
- **Degree**: The highest power of the actual polynomial, equals ``order - 1``

For example, 3rd-order B-spline corresponds to 2nd-degree (quadratic) polynomial with continuous first derivative.

**de Boor Recursive Algorithm**

de Boor algorithm is the standard method for computing B-spline basis functions:

**0-order basis function** (indicator function):

.. math::

    B_{i,0}(x) = \begin{cases} 
    1 & \text{if } t_i \leq x < t_{i+1} \\
    0 & \text{otherwise}
    \end{cases}

**k-order basis function** (recursive definition):

.. math::

    B_{i,k}(x) = \frac{x - t_i}{t_{i+k} - t_i} B_{i,k-1}(x) + \frac{t_{i+k+1} - x}{t_{i+k+1} - t_{i+1}} B_{i+1,k-1}(x)

where :math:`t_i` are the knot points.

**Algorithm Properties**:

1. **Local Support**: Each basis function is non-zero only in a limited interval
2. **Partition of Unity**: Sum of all basis functions equals 1 at any point
3. **Continuity**: k-order B-spline has :math:`C^{k-2}` continuity

**Interpretability of B-Spline Grid**

B-spline grids have natural interpretability advantages:

1. **Visual Understanding**: Each basis function's shape is visible and can be plotted
2. **Local Control**: Each grid interval corresponds to a local basis function
3. **Smoothness Guarantee**: Learned functions are naturally smooth
4. **Symbolic Expression**: B-splines can be converted to piecewise polynomial expressions

**Adaptive Grid**

KAN supports adaptive grid updates, dynamically adjusting grid point positions based on input data distribution to better fit the data.

**Why Adaptive Grid is Needed**

Fixed grids have problems with non-uniform data distributions:

1. **Sparse Data Regions**: Grid points too dense, wasting computation
2. **Dense Data Regions**: Grid points too sparse, insufficient fitting accuracy
3. **Boundary Effects**: Fixed grids may not cover actual data range

**Adaptive Grid Algorithm**

adnn's KAN implementation uses the following adaptive strategy:

**Step 1: Compute Current Spline Output**

.. code-block:: python

    splines = self.b_splines(x)
    unreduced_spline_output = splines @ orig_coeff

**Step 2: Build Adaptive Grid**

Based on actual data distribution:

.. math::

    \text{grid}_{\text{adaptive}} = \text{sorted_data}\left[\text{linspace}(0, N-1, \text{grid_size}+1)\right]

**Step 3: Build Uniform Grid**

Covering data range with uniform spacing:

.. math::

    \text{grid}_{\text{uniform}} = \text{linspace}(\min(x)-\epsilon, \max(x)+\epsilon, \text{grid_size}+1)

**Step 4: Mix Grids**

Combining adaptive and uniform grids using ``grid_eps``:

.. math::

    \text{grid} = \text{grid_eps} \cdot \text{grid}_{\text{uniform}} + (1 - \text{grid_eps}) \cdot \text{grid}_{\text{adaptive}}

**Step 5: Extend Boundaries**

Adding extra nodes at both ends:

.. code-block:: python

    grid = concatenate([
        grid[:1] - step * arange(spline_order, 0, -1),
        grid,
        grid[-1:] + step * arange(1, spline_order + 1)
    ])

**Step 6: Update Spline Coefficients**

Using least squares to map old grid to new grid:

.. code-block:: python

    self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output).detach())

**Algorithm Advantages**:

1. **Data-Driven**: Grid automatically adapts to data distribution
2. **Smooth Transition**: Mixing strategy avoids training instability
3. **Computationally Efficient**: Only updates when necessary (e.g., every 20 epochs)

KAN Network Application Scenarios
----------------------------------

KAN networks are particularly suitable for the following scenarios:

**1. Tasks Requiring High Interpretability**

- Scientific computing and physical modeling
- Tasks requiring understanding of feature importance
- Explainable AI (XAI) applications

**2. Function Fitting and Symbolic Regression**

- Discovering mathematical formulas behind data
- Physical law discovery
- Equation fitting

**3. Few-Shot Learning**

- Higher parameter efficiency
- Better performance with limited data
- Avoids overfitting

**4. Tasks Requiring Smooth Outputs**

- B-splines provide smooth function approximation
- Suitable for applications requiring continuous derivatives
- Physical simulation and control systems

**5. Comparison with Traditional MLPs**

+----------------------+----------------+------------------------+
| Feature              | MLP            | KAN                    |
+======================+================+========================+
| Activation           | Fixed          | Learnable (B-spline)   |
+----------------------+----------------+------------------------+
| Interpretability     | Low            | High                   |
+----------------------+----------------+------------------------+
| Parameter Efficiency | Average        | High                   |
+----------------------+----------------+------------------------+
| Training Speed       | Fast           | Slower                 |
+----------------------+----------------+------------------------+
| Use Cases            | General        | Scientific, XAI        |
+----------------------+----------------+------------------------+

adnn's KAN Module
--------------------

adnn provides a complete KAN implementation in the ``adnn.nn.kan`` module:

**Main Components**:

- ``KANLinear``: KAN linear layer, the core building block
- ``KAN``: Multi-layer KAN network container

**Features**:

- Efficient matrix multiplication implementation
- Support for adaptive grid updates
- L1 regularization and entropy regularization
- Full compatibility with adnn autograd

KANLinear Module
----------------

**Structure Description**

KANLinear is the basic building block of KAN networks, containing the following parameters:

**Parameters**:

- ``in_features``: Input feature dimension
- ``out_features``: Output feature dimension
- ``grid_size``: Grid size, controls the number of B-spline segments (default: 5)
- ``spline_order``: B-spline order, controls smoothness (default: 3)
- ``scale_noise``: Noise scaling coefficient for initialization (default: 0.1)
- ``scale_base``: Base function weight scaling coefficient (default: 1.0)
- ``scale_spline``: Spline weight scaling coefficient (default: 1.0)
- ``enable_standalone_scale_spline``: Whether to enable independent spline scaling (default: True)
- ``base_activation``: Base function activation function (default: SiLU)
- ``grid_eps``: Interpolation coefficient for grid updates (default: 0.02)
- ``grid_range``: Grid value range (default: [-1, 1])

**Internal Parameters**:

- ``base_weight``: Base function path weights, shape ``(out_features, in_features)``
- ``spline_weight``: Spline path weights, shape ``(out_features, in_features, grid_size + spline_order)``
- ``spline_scaler``: Spline scaling factor, shape ``(out_features, in_features)`` (optional)
- ``grid``: B-spline grid points, shape ``(in_features, grid_size + 2*spline_order + 1)``

**Usage Examples**

Basic usage example:

.. code-block:: python

    import adnn
    from adnn.nn import KANLinear

    # Create KAN linear layer
    layer = KANLinear(
        in_features=10,
        out_features=5,
        grid_size=5,
        spline_order=3
    )

    # Input data
    x = adnn.randn(4, 10)  # (batch_size, in_features)

    # Forward pass
    output = layer(x)
    print(f"Output shape: {output.shape}")  # (4, 5)

Training with adaptive grid updates:

.. code-block:: python

    # Update grid during training
    for epoch in range(num_epochs):
        for batch in dataloader:
            x, y = batch
            
            # Update grid every few epochs
            if epoch % 20 == 0:
                layer.update_grid(x)
            
            output = layer(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

Using regularization:

.. code-block:: python

    # Compute regularization loss
    reg_loss = layer.regularization_loss(
        regularize_activation=1.0,
        regularize_entropy=1.0
    )
    
    # Total loss = task loss + regularization loss
    total_loss = task_loss + 0.01 * reg_loss

KAN Container Module
--------------------

**Structure Description**

KAN is a container for multi-layer KAN networks, automatically stacking multiple KANLinear layers.

**Parameters**:

- ``layers_hidden``: List of hidden layer dimensions, e.g., ``[28*28, 64, 10]``
- ``grid_size``: Grid size (default: 5)
- ``spline_order``: B-spline order (default: 3)
- ``scale_noise``: Noise scaling coefficient (default: 0.1)
- ``scale_base``: Base function weight scaling coefficient (default: 1.0)
- ``scale_spline``: Spline weight scaling coefficient (default: 1.0)
- ``base_activation``: Base function activation function (default: SiLU)
- ``grid_eps``: Grid update interpolation coefficient (default: 0.02)
- ``grid_range``: Grid value range (default: [-1, 1])

**Usage Examples**

Create multi-layer KAN network:

.. code-block:: python

    from adnn.nn import KAN

    # Create multi-layer KAN network
    model = KAN(
        layers_hidden=[784, 64, 32, 10],
        grid_size=5,
        spline_order=3
    )

    # Input data
    x = adnn.randn(4, 784)

    # Forward pass
    output = model(x)
    print(f"Output shape: {output.shape}")  # (4, 10)

Update grid during training:

.. code-block:: python

    # Update grid during forward pass
    output = model(x, update_grid=True)

Complete training example:

.. code-block:: python

    import adnn
    from adnn.nn import KAN
    from adnn.optim import Adam

    # Create model
    model = KAN([784, 64, 10], grid_size=5, spline_order=3)
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = adnn.nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(100):
        for batch_idx, (data, target) in enumerate(train_loader):
            # Flatten images
            data = data.view(data.size(0), -1)
            
            # Update grid every 20 epochs
            update_grid = (epoch % 20 == 0 and batch_idx == 0)
            
            # Forward pass
            output = model(data, update_grid=update_grid)
            
            # Compute loss
            loss = criterion(output, target)
            
            # Add regularization
            reg_loss = model.regularization_loss()
            total_loss = loss + 0.01 * reg_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

KAN Design Guidelines
---------------------

1. **Grid Size Selection**:
   
   - Small grid (3-5): Suitable for simple functions, fewer parameters
   - Large grid (10-20): Suitable for complex functions, but more parameters
   - Recommend starting with 5 and adjusting based on task

2. **Spline Order Selection**:
   
   - 1st order: Linear splines, discontinuous derivatives
   - 3rd order: Cubic splines, recommended default
   - 5th order: Higher smoothness, but more computation

3. **Grid Update Strategy**:
   
   - Update frequently in early training (every 10-20 epochs)
   - Reduce update frequency in later training
   - Avoid updating every batch (computational overhead)

4. **Regularization Usage**:
   
   - L1 regularization promotes sparsity
   - Entropy regularization promotes selectivity
   - Regularization coefficient recommended 0.001-0.01
   - Gradient clipping prevents gradient explosion
