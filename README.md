# **Fourth Down – NFL Prediction Software**

## **Project Overview**

Fourth Down is an NFL prediction website that I created using Python and Streamlit. The main purpose of this project is to predict the winners of NFL games using machine learning and historical team statistics.

The website allows users to select two NFL teams and see their predicted chances of winning. It also includes upcoming NFL games, team standings, and information about the machine learning models used.

**Website:** [https\://fourth-down.streamlit.app/](https://fourth-down.streamlit.app/)

**GitHub:** [https\://github.com/mikabellis/nfl-predictor](https://github.com/mikabellis/nfl-predictor)

## **Why I Chose This Project**

I chose to make an NFL prediction website because I wanted to learn more about machine learning and how it can be used to make predictions using real data. I thought it would be interesting to see if a computer could identify patterns in NFL statistics to predict which team is more likely to win while making it interactive.

## **Goals of the Project**

My main goal was to create a working NFL prediction website that uses machine learning.

Some of my other goals included:

* Predicting NFL game winners using historical statistics.  
* Displaying the probability of each team winning.  
* Comparing multiple machine learning algorithms.  
* Including upcoming NFL games and their dates.  
* Displaying team standings and statistics.  
* Creating a website that is easy to navigate.  
* Keeping the NFL data updated as the season progresses.

## **Software and Technologies Used**

**Python:** The main programming language used for the project.

**Streamlit:** Used to create the website and display predictions, statistics, and charts.

**Pandas:** Used to load, organize, and process NFL data.

**Scikit-learn:** Used to train, test, and compare the machine learning models.

**nflverse:** Provided historical NFL game results and statistics used to train the models.

**GitHub:** Used to store my code and keep track of changes.

**Streamlit Community Cloud:** Used to deploy the website so other people can access it.

## **How the Project Works**

Fourth Down uses historical NFL data to learn patterns between team statistics and game results.

The program uses 26 features for each matchup, including win percentage, average points scored and allowed, recent performance, Elo ratings, offensive and defensive EPA, strength of schedule, and rest days. The program first loads the NFL data and calculates the statistics for each team. These statistics are then used to train the machine learning models.

When a user selects two teams, the program gathers their statistics and passes them into the trained model. The model calculates the probability of the home team winning, and the website displays both teams' chances of winning. The website also allows users to view upcoming games, standings, and model performance.

## **Machine Learning Algorithms**

I tested three different machine learning algorithms to see which one performed best.

### **Logistic Regression**

Logistic Regression uses a mathematical formula to calculate the probability of a team winning. It looks at the different NFL statistics and gives them weights based on what it learned during training.

I used Logistic Regression because it is a simpler model and provides a good baseline to compare against the other algorithms.

### **Random Forest**

Random Forest uses multiple decision trees to make predictions. Each tree learns patterns from the NFL data, and the model combines their predictions to calculate a final probability.

I used Random Forest because it can recognize more complicated relationships between statistics.

Random Forest ended up being the model selected for my project because it had the lowest validation Brier score.

### **Histogram Gradient Boosting**

Histogram Gradient Boosting also uses decision trees, but it builds them one at a time. Each new tree attempts to correct errors from the previous trees.

I tested this algorithm because it can identify complicated patterns and sometimes performs better than other models.

### **Why I Compared Multiple Models**

I didn't want to assume that one algorithm would automatically be the best. Each algorithm learns differently, so I compared their performance using the same NFL statistics.

I selected the best model based on its Brier score, which measures how accurate the predicted probabilities are compared to the actual game results. A lower Brier score is better.

Random Forest had the best validation Brier score out of the models I tested, so I used it for the website's predictions.

## **Training and Testing**

I used NFL data starting from the 2020 season. The models were trained using earlier seasons and validated using 2023 and 2024 data. I then used the 2025 season as a separate test to see how well the models performed on games they had not previously seen.

After selecting the best model, I retrained it using data through 2025 so it could predict games during the 2026 season.

One important part of the project was preventing data leakage. Data leakage happens when a model accidentally uses information that would not have been available before a game.To avoid this, the program calculates team statistics using only games that happened before the matchup being predicted.

I also tried to reduce overfitting, which happens when a model memorizes training data instead of learning patterns that work on new games. I did this by comparing different model settings and evaluating the models on separate NFL seasons.

## **Code Structure**

I separated my project into different Python files to keep everything organized. Each file handles a different part of the website or machine learning process.

* **app.py:** The main file that runs the Streamlit website and displays the different pages.  
* **build\_epa.py:** Processes NFL play-by-play data to calculate offensive and defensive EPA statistics.  
* **comparison\_dashboard.py:** Displays comparisons between the machine learning models.  
* **dashboard\_addition.py:** Contains additional features and visualizations for the website.  
* **data.py:** Loads historical NFL data and prepares the 26 features used for predictions.  
* **model\_comparison.py:** Trains and compares Logistic Regression, Random Forest, and Histogram Gradient Boosting.  
* **model.py:** Handles the machine learning model and generates predictions for NFL games.  
* **reliability\_analysis.py:** Analyzes how reliable the model's predicted probabilities are.  
* **reliability\_dashboard.py:** Displays information about prediction reliability.  
* **requirements.txt:** Lists the Python libraries needed to run the project.  
* **standings.py:** Calculates and displays NFL team standings.  
* **upcoming.py:** Displays upcoming NFL games and their predicted win probabilities.

Separating my code into multiple files made it easier to find errors and make changes without having to go through one large file. It also helped me understand how the different parts of the project work together.

## **Core Features of the Software**

Some of the main features of Fourth Down include:

* An interactive website where users can select NFL teams.  
* Machine learning predictions based on 26 features.  
* Win probabilities for both teams.  
* Upcoming NFL games and schedules.  
* NFL standings and team statistics.  
* Model performance comparisons.  
* Feature importance showing which statistics affect prediction quality.  
* Updated NFL data as new games become available.

One important characteristic of the software is that it uses real NFL data instead of randomly selecting winners.

The predictions are still estimates, so the model will not always be correct. Football games can be unpredictable because of injuries, turnovers, weather, and other factors that might not be fully represented in the data.

## **Challenges and Frustrations**

At first, I had issues setting up the Python environment and installing the libraries needed for the project. I also ran into errors when connecting the machine learning model to the Streamlit website.

Another challenge was working with NFL data. I had to make sure the statistics were organized correctly and that the model wasn't using information from future games. I also spent time trying to improve the website's appearance and make the predictions easier for users to understand.

## **What I Am Proud Of**

I am proud of this project because I was able to create a working website that uses machine learning to make NFL predictions. Before starting, I wasn't completely sure how I would connect the NFL data, machine learning models, and website together.Seeing the finished website work after dealing with different errors was probably the most rewarding part of the project.

