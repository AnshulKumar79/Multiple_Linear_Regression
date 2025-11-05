# Multiple_Linear_Regression
Understanding of multiple linear regression algorithm of machine learning along with its implementation.

##  Understanding Multiple Linear Regression (MLR)

### The Core Idea

**Multiple Linear Regression (MLR)** is a machine learning algorithm used to model the relationship between **two or more independent variables** (also called features or predictors) and a **single continuous dependent variable** (the target or output).

It's a direct extension of Simple Linear Regression (SLR), which only uses one feature.

* **Simple Linear Regression:** Fits a 2D **line** to the data.
    * *Example:* `Square Footage` ---> `Price`
* **Multiple Linear Regression:** Fits a **plane** (in 3D) or a **hyperplane** (in 4D+) to the data, using all features at once.
    * *Example:* `Square Footage` + `Bedrooms` + `Age`---> `Price`

The algorithm's goal is to find the optimal mathematical formula that combines the features to best predict the output.

### The Core Equation

The mathematical formula for MLR is a straightforward extension of the line equation (y = mx + b):
**Y = b_0 + b_1X_1 + b_2X_2 + ... + b_nX_n + Error**

Here is a breakdown of each component:

* Y: The **dependent variable** (output) we are trying to predict (e.g., `predicted_price`).
* **X_1, X_2, ..., X_n: The **independent variables** (features) we are using to make the prediction (e.g., `sq_footage`, `bedrooms`, `age`).
* b_0: The **intercept** (or bias). This is the baseline value of Y if all features (X_1, ..., X_n) were zero.
* **b_1, b_2, ..., b_n: The **coefficients** (or weights) for each feature. Each b_i represents the *change* in Y for a one-unit increase in its corresponding feature X_i, **assuming all other features are held constant.**
    * For example, if $b_1$ (for `sq_footage`) is **150**, it means that for every 1 additional square foot, the price is expected to increase by $150, holding the number of bedrooms and age constant.
* Error: The **error term** (or residual). This represents the part of Y that our model cannot explain—the difference between the actual value and the model's prediction.

### How Does the Algorithm "Learn"?

The "learning" process is all about finding the **best possible values for the coefficients** (b_0, b_1, b_2, ...).

The most common method to find these coefficients is called **Ordinary Least Squares (OLS)**. The goal of OLS is to find the hyperplane that **minimizes the sum of the squared errors**.

1.  **Error (Residual):** For every data point, the model calculates the error, which is the vertical distance between the *actual* value and the model's *predicted* value.
    
2.  **Square the Error:** This difference is squared: We do this to ensure all errors are positive and to give more weight (i.e., a larger penalty) to big mistakes.
3.  **Sum the Squares (SSE):** The model does this for *every single data point* in the training set and adds all the squared errors together.

The algorithm's goal is to find the specific combination of coefficients (b_0, b_1, ...) that makes this total sum as small as possible.

In practice, this is solved using calculus and linear algebra to find the exact coefficient values that best fit the data. Libraries like `scikit-learn` handle all this complex math for us when we call `model.fit()`.
