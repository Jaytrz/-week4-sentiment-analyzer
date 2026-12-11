My sentiment analyzer was 82.50% accurate on the original test dataset. It classified 330 of 400 movie reviews correctly.

According to the confusion matrix, the sentiment analysis model classified 161 negative reviews and 169 positive reviews correctly. It misclassified 39 negative reviews as positive and 31 positive reviews as negative.

My model worked quite well on regular movie reviews; however, it showed poor results when tested on more challenging language.

Negation = 40% (2/5)
Sarcasm = 40% (2/5)
Mixed Sentiment = 60% (3/5) 
Intensity = 60% (3/5) 
Domain Shift = 100% (5/5)

The overall challenge set accuracy was 56% (14/25).

The most significant difference between original test accuracy (82.50%) and challenge set accuracy (56%).

The most challenging categories were Negation and Sarcasm because they both scored 40%.

My model could not understand the relation of words in Negation because words "good" and "not good" share common words but mean opposite things. My TF-IDF model cannot distinguish the influence of the word "not" on the sentence meaning. My model has trouble with detecting sarcasm because the review could include positive words while expressing a negative attitude. My sentiment analyzer is mostly concerned about words rather than their true meaning.

I would attempt to use bigrams to improve processing of negations in my model. With the use of bigrams, the model is capable of distinguishing between such feature combinations as "not good" and "not bad".
This would enable the model to identify certain word relations, which it is currently unable to recognize. The problem with bigrams is that they generate extra features, which take up additional memory and time during training and require additional data.

Another improvement I would consider applying to my model is to use a sequential approach, which processes words in their order.
I would not deploy the model as a sole classifier of customer reviews. Even though it scored 82.50% accuracy on regular reviews, it failed to do so with a challenge set, reaching merely 56% accuracy. If the company decided to use this analyzer to redirect angry customers to a human worker, sarcastic customers would be misclassified as satisfied, because the analyzer would see the positive words and not the intention.
