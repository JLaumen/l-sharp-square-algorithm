/**
 * Executes single steps like {@link Explorer}, but also returns the state after a bug, as {@code <state>!}, because the
 * learner of the paper on automata models for bug description continues words beyond the bug.
 */
public class BugExplorer extends Explorer {
    private BugExplorer(String[] arguments) throws ReflectiveOperationException {
        super(arguments);
    }

    @Override
    protected String result(int state, int input, boolean bug) throws ReflectiveOperationException {
        return target(state, input) + (bug ? "!" : "");
    }

    public static void main(String[] arguments) throws Exception {
        new BugExplorer(arguments).answerRequests();
    }
}
