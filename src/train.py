from autograd.tensor import Tensor


def train(model, X, y, loss_fn, optimizer, epochs=100):

    X = Tensor(X)
    history = []

    for epoch in range(epochs):
        pred = model.forward(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.data)
        print(f"epoch {epoch} loss {loss.data}")

    return history