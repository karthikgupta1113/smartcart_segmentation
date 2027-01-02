# SmartCart Customer Segmentation

This is one of my minor projects. I built it to understand how machine learning and full stack work together, and to learn how to deploy a model.

Live link: https://smartcart-segmentation.vercel.app/

## About

SmartCart is an e-commerce platform that uses the same marketing for all customers. In this project, I group the customers into 4 types, so we can decide what to do for each type.

You can enter one customer's details, or upload a CSV file to get a summary of many customers. The required columns are shown on the page.

## Who is it for...

It is for marketing teams and analysts in e-commerce who want to understand their customers and plan better.

## How it helps

- Send the right offer to the right type of customer, instead of the same offer to everyone.
- Find customers who may leave and try to bring them back.
- See who visits the website but does not buy much.
- Know whether to reach a customer through web, catalog or store.
- Plan festival offers for each type.

## How I trained the model

I cleaned the data, created a few new features like age and total spending, and removed outliers. Then I encoded and scaled the data, reduced it to 3 components using PCA, and used KMeans to make 4 clusters.

I named the clusters after checking their averages:

- Family shoppers: low income, low spending, live with a partner
- Loyal high-value: good income and spending, mostly with a partner
- High-value singles: highest income and spending
- Digital browsers: low spending, live alone

In the notebook I also tried Agglomerative clustering. I used KMeans in the app because it can predict new customers.

## Extra logic

Along with the model, I added some simple rules:

- If the last purchase was more than 75 days ago, the customer is at risk of leaving.
- If the customer visits the website often but buys very little, we send cart reminders.
- The app also shows the best channel, a suggestion and a festival offer.

## Files

- `SmartCart Clustering System.pdf`: problem statement
- `smartcart_customers.csv`: dataset
- `smartcart.ipynb`: my training work
- `train.py`: trains and saves the model
- `app.py`: backend
- `templates` and `static`: web page

## Run it on your system

```bash
pip install -r requirements.txt
python app.py
```

## Limitations

The cluster names are not perfect. For example, "High-value singles" also has many customers with partners. The suggestions are basic ideas and are not tested on real customers.
