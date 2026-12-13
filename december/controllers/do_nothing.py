from controllers.base import Controller


class DoNothing(Controller):
    def act(self, obs):
        return 0.0, 0.0
