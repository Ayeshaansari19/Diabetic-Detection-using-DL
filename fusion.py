def hybrid_predict(image_score, data_score, w1=0.6, w2=0.4):
    final_score = (w1*image_score) + (w2*data_score)
    if final_score > 0.5:
        return "Diabetic", final_score
    else:
        return "Non-Diabetic", final_score
