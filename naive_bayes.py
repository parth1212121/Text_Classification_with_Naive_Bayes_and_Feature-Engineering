import numpy as np

class NaiveBayes:
    def __init__(self):
        self.class_phi = {}  
        self.word_class_param = {1: {}, 2: {}, 3: {}, 4: {}} 
        
        self.freq_class = {}  
        self.class_doc_sz = {}  
        self.word_class_freq = {1: {}, 2: {}, 3: {}, 4: {}}
        
        self.vocab_size = 0 
        self.lap_smooth = 0

    def fit(self, df, smoothing, class_col="Class Index", text_col="Tokenized Description"):
        """
        Train the Naive Bayes model by computing class and word probabilities.
        """

        self.lap_smooth = float(smoothing)
        ind =0

        for index, row in df.iterrows():
           
            ind+=1
            curr_class = row[class_col]
            doc_sz = len(row[text_col])

            if curr_class not in self.freq_class:
                self.freq_class[curr_class] = 0
                self.class_doc_sz[curr_class] = 0
                self.word_class_freq[curr_class] = {}

            self.freq_class[curr_class] += 1
            self.class_doc_sz[curr_class] += doc_sz

            for word in row[text_col]:
                if word not in self.word_class_freq[curr_class]:
                    self.word_class_freq[curr_class][word] = 0
                self.word_class_freq[curr_class][word] += 1

       
        unique_words = set()
        for class_words in self.word_class_freq.values():
            unique_words.update(class_words.keys())
        self.vocab_size = len(unique_words)

       
        for this_class in self.freq_class:
            self.word_class_param[this_class] = {}
            total_words_in_class = self.class_doc_sz[this_class]

            for word, freq in self.word_class_freq[this_class].items():
                self.word_class_param[this_class][word] = (freq + self.lap_smooth) / (total_words_in_class + self.vocab_size * self.lap_smooth)

 
        total_docs = len(df)
        for this_class in self.freq_class:
            self.class_phi[this_class] = self.freq_class[this_class] / total_docs

        
        print("Scanned all the training documents !!")

        """Learn the parameters of the model from the training data.
        Classes are 1-indexed

        Args:
            df (pd.DataFrame): The training data containing columns class_col and text_col.
                each entry of text_col is a list of tokens.
            smoothening (float): The Laplace smoothening parameter.
        """
    
    def predict(self, df, text_col = "Tokenized Description", predicted_col = "Predicted"):
        """
        Predict the class of the input data by filling up column predicted_col in the input dataframe.

        Args:
            df (pd.DataFrame): The testing data containing column text_col.
                each entry of text_col is a list of tokens.
        """

        df[predicted_col] = np.nan 

        ind = 0
        
        for index, row in df.iterrows():
            max_log_prob = -np.inf
            best_class = None

            ind+=1

            for poss_class in self.freq_class:
                
                log_prob = np.log(self.class_phi[poss_class])  

                for word in row[text_col]:
                    if word in self.word_class_param[poss_class]:
                        log_prob += np.log(self.word_class_param[poss_class][word])  
                    else:
                      
                        log_prob += np.log((self.lap_smooth) / (self.class_doc_sz[poss_class] + (self.lap_smooth)*(self.vocab_size)))
               
                if log_prob > max_log_prob:
                    max_log_prob = log_prob
                    best_class = poss_class

            df.at[index, predicted_col] = best_class  

        return df  
        
    def accuracy(self, df, class_col="Class Index", predicted_col="Predicted"):
        """
        Calculate the accuracy of the classifier on a given dataset.
        """
        correct_predictions = (df[class_col] == df[predicted_col]).sum()
        total_predictions = len(df)
        return correct_predictions / total_predictions
