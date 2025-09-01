import os 
import torch 
import data_setup, model_builder, engine, utils 

def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    epochs = 100
    trainDataLoader, testDataLoader = data_setup.createDataloaders(device=device)

    model = model_builder.FitnessClassModel(inputShape=12).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    engine.train(model=model, trainDataLoader=trainDataLoader, testDataLoader=testDataLoader, loss_fn=loss_fn, optimizer=optimizer, epochs=epochs, device=device)

    utils.saveModel(model=model, targetDir="models", modelName="synthetic_fitness_model_v3.pth")


if __name__ == '__main__':
    run()