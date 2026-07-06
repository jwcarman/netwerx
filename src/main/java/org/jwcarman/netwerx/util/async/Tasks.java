package org.jwcarman.netwerx.util.async;

import java.util.List;
import java.util.concurrent.StructuredTaskScope;
import java.util.concurrent.StructuredTaskScope.FailedException;
import java.util.concurrent.StructuredTaskScope.Joiner;
import java.util.concurrent.StructuredTaskScope.Subtask;
import java.util.function.Supplier;

public class Tasks {

// -------------------------- STATIC METHODS --------------------------

    public static <T> List<T> executeAll(List<Supplier<T>> tasks) {
        try (var scope = StructuredTaskScope.open(Joiner.<T>allSuccessfulOrThrow())) {
            tasks.forEach(task -> scope.fork(task::get));
            return scope.join().map(Subtask::get).toList();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new TaskExecutionException("Task execution interrupted", e);
        } catch (FailedException e) {
            throw new TaskExecutionException("Task execution failed", e.getCause());
        }
    }

// --------------------------- CONSTRUCTORS ---------------------------

    private Tasks() {
        // Prevent instantiation
    }

}
